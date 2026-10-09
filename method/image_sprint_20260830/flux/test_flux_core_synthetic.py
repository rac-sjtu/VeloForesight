#!/usr/bin/env python3
"""Deterministic synthetic schedule/interface test; it is not an experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import types
from datetime import datetime, timezone
from pathlib import Path

import torch

from image_ours_core_flux import FrozenCoreConfig, UnifiedFluxCore


SCHEDULES = {
    10: [0, 1, 2, 3, 4, 6, 11, 19, 30, 44],
    14: [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 31, 38, 46],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FlowMatchEulerDiscreteScheduler:
    def __init__(self, device: torch.device) -> None:
        self.sigmas = torch.linspace(1.0, 0.0, 51, device=device)


class FakeTransformer:
    def __init__(self) -> None:
        self.real_calls = 0

    def forward(self, *args, **kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        self.real_calls += 1
        return types.SimpleNamespace(sample=(0.25 * hidden + 0.01 * self.real_calls))


def run_budget(device: torch.device, nfe: int) -> dict:
    transformer = FakeTransformer()
    pipe = types.SimpleNamespace(
        transformer=transformer,
        scheduler=FlowMatchEulerDiscreteScheduler(device),
    )
    core = UnifiedFluxCore(
        pipe,
        actual_steps=SCHEDULES[nfe],
        total_steps=50,
        config=FrozenCoreConfig(),
    )
    core.install()
    hidden = torch.linspace(-1.0, 1.0, 2 * 64 * 8, device=device).reshape(2, 64, 8)
    finite_outputs = True
    for step in range(50):
        result = transformer.forward(hidden_states=hidden, return_dict=True)
        hidden = result.sample
        finite_outputs = finite_outputs and bool(torch.isfinite(hidden).all())
    core.uninstall()
    passed = (
        core.step == 50
        and transformer.real_calls == nfe
        and core.actual_forward_indices == SCHEDULES[nfe]
        and core.sccv_predict_count == 50 - nfe
        and core.statecons_apply_count == core.cga_apply_count
        and finite_outputs
    )
    return {
        "nfe": nfe,
        "status": "PASS" if passed else "FAIL",
        "transformer_calls": transformer.real_calls,
        "actual_forward_indices": core.actual_forward_indices,
        "sccv_predict_count": core.sccv_predict_count,
        "statecons_apply_count": core.statecons_apply_count,
        "cga_apply_count": core.cga_apply_count,
        "finite_outputs": finite_outputs,
        "final_tensor_sha256": hashlib.sha256(
            hidden.detach().float().cpu().numpy().tobytes()
        ).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This interface test requires CUDA.")
    device = torch.device("cuda:0")
    budgets = {str(nfe): run_budget(device, nfe) for nfe in (10, 14)}
    passed = all(record["status"] == "PASS" for record in budgets.values())
    output = {
        "schema_version": 1,
        "status": "PASS" if passed else "FAIL",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "synthetic interface and schedule validation only; not an image experiment",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "core_source_sha256": sha256_file(
            Path(__file__).with_name("image_ours_core_flux.py")
        ),
        "test_source_sha256": sha256_file(Path(__file__)),
        "budgets": budgets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
