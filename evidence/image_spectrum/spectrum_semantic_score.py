#!/usr/bin/env python3
"""Score preserved Spectrum DrawBench200 images without regenerating them."""

import csv
import datetime
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import clip
import torch
from PIL import Image

ROOT = Path('/root/autodl-tmp/IMAGE_BASELINES_DRAWBENCH200')
SUPPLEMENT = ROOT / 'SPECTRUM_SUPPLEMENT_20260925'
sys.path.insert(0, str(ROOT / 'EVAL_DEPS'))
import ImageReward  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'DIFFUSERS_OFFLINE'):
        if os.environ.get(key) != '1':
            raise RuntimeError(f'{key}=1 is required')
    gate = json.loads((SUPPLEMENT / 'TRANSFER_800_SHA256_PASS.json').read_text())
    if gate.get('status') != 'PASS' or gate.get('file_count') != 1600:
        raise RuntimeError('Source transfer gate is not complete')
    manifest_path = SUPPLEMENT / 'SOURCE_800_SHA256_MANIFEST.json'
    manifest = json.loads(manifest_path.read_text())
    if sha256(manifest_path) != gate['source_manifest_sha256']:
        raise RuntimeError('Source manifest changed')
    prompts = json.loads((ROOT / 'FREEZE.json').read_text())['prompts_in_original_order']
    if len(prompts) != 200:
        raise RuntimeError('DrawBench200 prompt count changed')

    image_reward_weight = ROOT / 'EVAL_MODELS/ImageReward/ImageReward.pt'
    image_reward_config = ROOT / 'EVAL_MODELS/ImageReward/med_config.json'
    clip_weight = Path('/root/.cache/vbench/clip_model/ViT-L-14.pt')
    model_gate = json.loads((ROOT / 'EVAL_MODELS/EVAL_MODELS_PREFETCH_COMPLETE.json').read_text())
    if model_gate.get('status') != 'PASS' or sha256(image_reward_weight) != model_gate['sha256']:
        raise RuntimeError('ImageReward weight gate failed')
    if not image_reward_config.is_file() or not clip_weight.is_file():
        raise RuntimeError('Offline scoring weights missing')

    torch.set_grad_enabled(False)
    reward = ImageReward.load(str(image_reward_weight), device='cuda:0', med_config=str(image_reward_config))
    clip_model, preprocess = clip.load(str(clip_weight), device='cuda:0', jit=False)
    clip_model.eval()
    text_features = {}
    with torch.no_grad():
        for index, prompt in enumerate(prompts):
            tokens = clip.tokenize([prompt], truncate=True).to('cuda:0')
            feat = clip_model.encode_text(tokens).float()
            text_features[index] = feat / feat.norm(dim=-1, keepdim=True)

    eval_dir = SUPPLEMENT / 'EVALUATION'
    eval_dir.mkdir(exist_ok=True)
    summaries = []
    for arm, source in manifest['arms'].items():
        if source['count'] != 200:
            raise RuntimeError(f'{arm}: source count changed')
        arm_dir = eval_dir / arm
        arm_dir.mkdir(exist_ok=True)
        rows = []
        for item in source['files']:
            index = item['index']
            prompt = prompts[index]
            if item['prompt'] != prompt or item['seed'] != 42:
                raise RuntimeError(f'{arm}/{index}: frozen identity changed')
            image = SUPPLEMENT / 'SOURCE_TREE' / item['image_rel']
            if image.stat().st_size != item['image_bytes'] or sha256(image) != item['image_sha256']:
                raise RuntimeError(f'{arm}/{index}: image hash changed')
            receipt = arm_dir / f'{index:04d}.json'
            if receipt.exists():
                row = json.loads(receipt.read_text())
                if row.get('status') != 'PASS' or row.get('image_sha256') != item['image_sha256']:
                    raise RuntimeError(f'{arm}/{index}: score receipt collision')
            else:
                ir = float(reward.score(prompt, str(image)))
                with torch.no_grad():
                    pixels = preprocess(Image.open(image).convert('RGB')).unsqueeze(0).to('cuda:0')
                    embedding = clip_model.encode_image(pixels).float()
                    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
                    cosine = float((embedding * text_features[index]).sum().item())
                row = {
                    'status': 'PASS', 'arm': arm, 'canonical_prompt_index': index,
                    'prompt': prompt, 'seed': 42, 'source_image': str(image),
                    'image_sha256': item['image_sha256'], 'image_reward': ir,
                    'clip_score_100cosine': 100 * cosine,
                    'generation_runtime_seconds': item['runtime_seconds'],
                }
                receipt.write_text(json.dumps(row, indent=2) + '\n')
            rows.append(row)
            if (index + 1) % 25 == 0:
                print(arm, 'scored', index + 1, flush=True)
        if sorted(row['canonical_prompt_index'] for row in rows) != list(range(200)):
            raise RuntimeError(f'{arm}: missing or duplicate score index')
        aggregate = {
            'status': 'PASS', 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'arm': arm, 'count': 200,
            'image_reward_mean': statistics.mean(row['image_reward'] for row in rows),
            'clip_score_100cosine_mean': statistics.mean(row['clip_score_100cosine'] for row in rows),
            'generation_latency_mean_200_seconds': statistics.mean(row['generation_runtime_seconds'] for row in rows),
            'image_reward_model': 'ImageReward-v1.0',
            'image_reward_sha256': model_gate['sha256'],
            'clip_model': 'OpenAI CLIP ViT-L/14',
            'clip_sha256': sha256(clip_weight),
            'clip_display_formula': '100 * cosine(normalized image embedding, normalized prompt embedding)',
            'source_manifest': str(manifest_path),
            'source_manifest_sha256': gate['source_manifest_sha256'],
            'per_image_directory': str(arm_dir),
        }
        aggregate_path = eval_dir / f'{arm}_AGGREGATE.json'
        if aggregate_path.exists():
            old = json.loads(aggregate_path.read_text())
            for key in ('status', 'count', 'image_reward_mean', 'clip_score_100cosine_mean'):
                if old.get(key) != aggregate[key]:
                    raise RuntimeError(f'{arm}: aggregate collision')
        else:
            aggregate_path.write_text(json.dumps(aggregate, indent=2) + '\n')
        summaries.append({'arm': arm, 'count': 200,
                          'image_reward': aggregate['image_reward_mean'],
                          'clip_score_100cosine': aggregate['clip_score_100cosine_mean'],
                          'generation_latency_mean_200_seconds': aggregate['generation_latency_mean_200_seconds'],
                          'source': str(aggregate_path)})
        print('AGGREGATE', arm, aggregate['image_reward_mean'], aggregate['clip_score_100cosine_mean'], flush=True)

    summary = {'status': 'PASS', 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'note': 'Existing 800 Spectrum images; no generation or fidelity rerun',
               'rows': summaries}
    summary_path = SUPPLEMENT / 'SPECTRUM_SEMANTIC_SUMMARY.json'
    if summary_path.exists():
        raise RuntimeError('Final semantic summary collision')
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    with (SUPPLEMENT / 'SPECTRUM_SEMANTIC_SUMMARY.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print('SPECTRUM_SEMANTIC_PASS', flush=True)


if __name__ == '__main__':
    main()
