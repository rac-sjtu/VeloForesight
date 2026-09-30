#!/usr/bin/env bash
set -Eeuo pipefail

GPU=${1:?gpu index required}
START=${2:?start occurrence required}
END=${3:?end occurrence required}
OUT=/root/autodl-tmp/VF_ABLATION_WAN_EV_FINAL_SUPPLEMENT_20260923
SRC=/root/autodl-tmp/HOLDLAST_WAN_20260920/code/holdlast_spectrum/src
PROMPTS=/root/autodl-tmp/HOLDLAST_WAN_20260920/manifests/prompts_32.txt
MODEL=/dev/shm/WAN_DIFFUSERS_EV_FINAL
PY=/root/miniconda3/envs/spectrum/bin/python

# Match the frozen six-arm launcher: no inherited optional Velo modules.
while IFS='=' read -r key _; do
  [[ "$key" == VELO_* ]] && unset "$key"
done < <(env)
export VELO_FIXED_SEED=1
export VELO_STATECONS_ENABLE=0
export VELO_STATECONS_CGA_ENABLE=0
export HF_HOME=/root/autodl-tmp/huggingface
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/huggingface/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SRC"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUT/receipts"
exec "$PY" "$OUT/code/wan_ev_final_replay.py" \
  --model "$MODEL" \
  --prompt-file "$PROMPTS" \
  --manifest "$OUT/config/EV_FINAL_MANIFEST.json" \
  --out "$OUT/receipts" \
  --start "$START" --end "$END" --gpu "$GPU"
