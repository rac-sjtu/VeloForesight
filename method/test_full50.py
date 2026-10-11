"""CPU-only checks for Full50 planning and non-invasive call accounting."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from method.full50_trace import Full50Trace
from method import run_image, run_video


class FakeTransformer:
    def __init__(self):
        self.hooks = []

    def register_forward_pre_hook(self, hook):
        self.hooks.append(hook)

        class Handle:
            def remove(_self):
                self.hooks.remove(hook)

        return Handle()

    def __call__(self):
        for hook in self.hooks:
            hook(self, ())


class FakeScheduler:
    def step(self):
        return object()


class Full50Checks(unittest.TestCase):
    def test_execution_trace_counts_real_calls_and_restores_scheduler(self):
        for forwards_per_step in (1, 2):
            pipe = SimpleNamespace(transformer=FakeTransformer(), scheduler=FakeScheduler())
            original_step = pipe.scheduler.step.__func__
            with Full50Trace(pipe) as trace:
                for _ in range(50):
                    for _ in range(forwards_per_step):
                        pipe.transformer()
                    pipe.scheduler.step()
            trace.verify(50, forwards_per_step)
            self.assertEqual(trace.physical_forward_calls, 50 * forwards_per_step)
            self.assertEqual(pipe.scheduler.step.__func__, original_step)
            self.assertFalse(pipe.transformer.hooks)

    def test_incomplete_trace_fails_closed(self):
        pipe = SimpleNamespace(transformer=FakeTransformer(), scheduler=FakeScheduler())
        with Full50Trace(pipe) as trace:
            pipe.transformer()
            pipe.scheduler.step()
        with self.assertRaisesRegex(RuntimeError, "Full50 executed"):
            trace.verify(50, 1)

    def test_image_plans_keep_acceleration_separate(self):
        for backbone in ("flux", "sd35"):
            base = dict(backbone=backbone, checkpoint=Path("/local/model"),
                        prompt="test prompt", prompt_file=None, prompt_index=0,
                        seed=42, height=1024, width=1024, guidance_scale=3.5,
                        output=Path("/local/output"))
            full = run_image.plan(SimpleNamespace(**base, full50=True, budget=None))
            fast = run_image.plan(SimpleNamespace(**base, full50=False, budget=14))
            self.assertEqual(full["logical_nfe"], 50)
            self.assertIsNone(full["exact_anchors"])
            self.assertEqual(full["predictor"], None)
            self.assertEqual(len(fast["exact_anchors"]), 14)
            self.assertNotIn("mode", fast)

    def test_video_plans_use_native_nocache_only_for_full50(self):
        with tempfile.TemporaryDirectory() as temp:
            prompts = Path(temp) / "prompts.txt"
            prompts.write_text("test prompt\n", encoding="utf-8")
            for backbone, physical in (("wan", 100), ("hunyuan", 50)):
                base = dict(backbone=backbone, checkpoint=Path("/local/model"),
                            prompt_file=prompts, prompt_index=0, seed=42,
                            output=Path("/local/output"))
                full = run_video.plan(SimpleNamespace(**base, full50=True, budget=None))
                fast = run_video.plan(SimpleNamespace(**base, full50=False, budget=13))
                self.assertEqual(full["logical_nfe"], 50)
                self.assertEqual(full["expected_physical_calls"], physical)
                self.assertIn("algo=nocache", full["command"])
                self.assertFalse(any("velocity_skip" in item for item in full["command"]))
                self.assertIn("algo=velocity_sccv_sf_9f_late", fast["command"])
                self.assertEqual(len(fast["exact_anchors"]), 13)
                self.assertNotIn("mode", fast)

    def test_video_full50_execution_uses_no_feedback_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "model_index.json").write_text("{}", encoding="utf-8")
            prompts = root / "prompts.txt"
            prompts.write_text("test prompt\n", encoding="utf-8")
            args = SimpleNamespace(backbone="wan", checkpoint=checkpoint,
                                   prompt_file=prompts, prompt_index=0, seed=42,
                                   output=root / "output", full50=True, budget=None,
                                   gpu=0)
            spec = run_video.plan(args)
            captured = {}

            def fake_run(_command, *, cwd, env, check):
                captured.update(env)
                sample_dir = args.output / "full50_wan_single"
                sample_dir.mkdir(parents=True)
                video = sample_dir / "0000__test_prompt.mp4"
                video.write_bytes(b"video stub")
                video.with_suffix(".json").write_text(json.dumps({
                    "prompt": spec["prompt"], "seed": 42, "prompt_index": 0,
                    "method": "nocache", "velocity_skip": False,
                    "full50_scheduler_updates_actual": 50,
                    "full50_physical_forward_calls_actual": 100,
                }), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with patch.object(run_video.subprocess, "run", side_effect=fake_run):
                self.assertEqual(run_video.execute(args, spec), 0)
            self.assertEqual(captured["VELO_FULL50_TRACE"], "1")
            self.assertNotIn("VELO_STATECONS_ENABLE", captured)
            self.assertNotIn("VELO_CGA_BOOST", captured)


if __name__ == "__main__":
    unittest.main()
