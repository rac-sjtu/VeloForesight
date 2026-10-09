#!/usr/bin/env bash
set -Eeuo pipefail

root=/root/autodl-tmp
work=$root/spgs_nfe9_13_20260902
repo=$root/VeloForesight/final_unified_global_base_20260828/full946_exec
python=/root/miniconda3/envs/spectrum/bin/python
driver=$repo/src/text_to_video_full946_indexed.py
model_path=$root/huggingface/hub/models--Wan-AI--Wan2.1-T2V-14B-Diffusers/snapshots/38ec498cb3208fb688890f8cc7e94ede2cbd7f68
manifest=$work/prequality/SPGS_SCHEDULES_PREQUALITY.json
authorization=$work/prequality/SPGS_FULL946_AUTOLAUNCH_AUTHORIZATION.json
results=$work/stage56/final/wan/SPGS_STAGE56_WAN_RESULTS.json
prompts=$root/VeloForesight/vbench_seed42/all_dimension_946.txt
validator=$work/scripts/validate_stage56_arm.py
gate_script=$work/scripts/prepare_spgs_wan_full946_gate.py
out=$work/full946/outputs
provroot=$work/full946/provenance/wan
logroot=$work/full946/logs/wan
completeroot=$work/full946/complete/wan
mkdir -p "$out" "$provroot" "$logroot" "$completeroot"

test "$(nvidia-smi -L | wc -l)" -eq 3
test -d "$model_path"
test -f "$validator"
test -f "$gate_script"
test -f "$authorization"
test -f "$results"
printf '%s  %s\n' 1c64ba5f1f28bf4bfc83132a4d0a8e449398911a17dfec0312eb5eca6c2efe93 "$manifest" | sha256sum -c -
printf '%s  %s\n' f9b50654f81ab732b9235d5bb91f0c3a4d152fac19249ce3a3a9185b2d80d8c3 "$prompts" | sha256sum -c -
printf '%s  %s\n' a9204acfc1d772c6f3e4ebdcbae32d8868ba7e882ada2df0d1c87d495087135e "$driver" | sha256sum -c -
printf '%s  %s\n' 92b8e4521f5a71ca03b6c164c69681cfbbe61cc3b08265d964a768b84b27c075 "$repo/src/pipelines/wan_pipeline.py" | sha256sum -c -
printf '%s  %s\n' d66dd0c5f87dbac012493ffd368c4c81e9c0671cadb46ffa6240379f826e60da "$repo/src/pipelines/wan_forward.py" | sha256sum -c -
test "$(grep -cve '^[[:space:]]*$' "$prompts")" -eq 946
"$python" "$gate_script"

schedule13='[0,1,2,3,4,6,9,12,17,23,30,38,45]'
schedule9='[0,1,2,3,4,7,15,27,42]'
test "$($python - "$manifest" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))['backbones']['wan']['schedules']
assert x['13']['final_schedule']==[0,1,2,3,4,6,9,12,17,23,30,38,45]
assert x['9']['final_schedule']==[0,1,2,3,4,7,15,27,42]
print('PASS')
PY
)" = PASS

export HF_HOME=$root/huggingface HUGGINGFACE_HUB_CACHE=$root/huggingface/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$repo/src
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

run_arm() {
  local nfe=$1 schedule=$2
  local exp="spgs_wan_ours_nfe${nfe}__FULL946"
  local prov="$provroot/$exp"
  local complete="$completeroot/$exp.complete"
  mkdir -p "$prov"
  if [[ -f "$complete" ]]; then
    echo "SPGS_FULL946_ALREADY_COMPLETE=$exp"
    return 0
  fi
  if [[ -d "$out/$exp" ]]; then
    local existing_count
    existing_count=$(find "$out/$exp" -maxdepth 1 -type f -name '*.mp4' | wc -l)
    if [[ "$existing_count" -eq 946 ]]; then
      "$python" "$validator" --output-base "$out" --exp "$exp" --expected-nfe "$nfe" --expected-schedule "$schedule" --expected-kind final --expected-backbone wan --expected-count 946 --expected-population FULL946 --receipt "$prov/recovered_complete_receipt.json"
      touch "$complete"
      echo "SPGS_FULL946_RECOVERED_COMPLETE=$exp"
      return 0
    elif [[ "$existing_count" -gt 0 ]]; then
      "$python" "$validator" --output-base "$out" --exp "$exp" --expected-nfe "$nfe" --expected-schedule "$schedule" --expected-kind final --expected-backbone wan --expected-count 946 --expected-population FULL946 --allow-partial --receipt "$prov/partial_resume_receipt.json"
    fi
  fi
  while IFS='=' read -r name _; do [[ "$name" == VELO_* ]] && unset "$name"; done < <(env)
  export VELO_FIXED_SEED=1
  export VELO_STATECONS_ENABLE=1 VELO_STATECONS_MODE=linear VELO_STATECONS_STRENGTH=0.35 VELO_STATECONS_CLIP=0.05
  export VELO_STATECONS_CGA_ENABLE=1 VELO_CGA_BOOST=0.45 VELO_CGA_DROP=0.35 VELO_CGA_MIN_GAIN=0.65 VELO_CGA_MAX_GAIN=1.40 VELO_CGA_MAX_REL=0.065 VELO_CGA_TRACE=0
  export VELO_NARROW_RAVR_ENABLE=0 VELO_TMR_ENABLE=0 VELO_TMR_TRACE_ENABLE=0 VELO_HTS_ENABLE=0 VELO_HTR_ENABLE=0 VELO_CGA_BYPASS_MOTION=0
  export VELO_UNIFIED_ANCHOR_SCHEDULE=0 VELO_UNIFIED_BASE_MOTION_ADAPTER=0 VELO_CGA_GAP_AWARE=0 VELO_CGA_BOOST_ATTEN_ENABLE=0 VELO_CGA_TAIL_AWARE=0
  export VELO_VASHRINK_ENABLE=0 VELO_CAST_ENABLE=0 VELO_SIAC_ENABLE=0 VELO_TCTR_ENABLE=0 VELO_PSTR_ENABLE=0 VELO_AGTMR_ENABLE=0 VELO_SEGTMR_ENABLE=0
  env | LC_ALL=C sort > "$prov/environment.txt"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv,noheader > "$prov/hardware.txt"
  printf 'backbone=wan\narm=ours_spgs\nactual_nfe=%s\nschedule=%s\ncore=SCCV+StateCons+CGA-B\npopulation=FULL946\ncount=946\nseed=42\nquality_used_to_select_schedule=NO\nautolaunch_class=STRONG_DOMINANCE\nspgs_manifest_sha256=1c64ba5f1f28bf4bfc83132a4d0a8e449398911a17dfec0312eb5eca6c2efe93\n' "$nfe" "$schedule" > "$prov/run_config.txt"
  sha256sum "$manifest" "$authorization" "$results" "$prompts" "$driver" "$repo/src/pipelines/wan_pipeline.py" "$repo/src/pipelines/wan_forward.py" "$provroot/FULL946_LAUNCH_GATE.json" > "$prov/source_population_authorization.sha256"
  cd "$repo"
  "$python" "$driver" model=wan14b "model.model_path=$model_path" algo=velocity_sccv_sf_9f_late algo.w=1.0 algo.m=4 algo.lam=0.1 \
    window_size=1 flex_window=False num_inference_steps=50 warmup_steps=5 seed=42 \
    ++algo.velocity_skip_predictor=sccv ++algo.velocity_skip_blend=0.30 \
    ++algo.velocity_skip_history=3 ++algo.velocity_skip_forecast_clip_ratio=0.12 \
    ++algo.velocity_skip_forecast_low_freq_ratio=1.0 ++algo.velocity_skip_curvature_gain=0.35 \
    ++algo.velocity_skip_curvature_clip_ratio=0.012 ++algo.velocity_skip_curvature_decay=12.0 \
    ++algo.velocity_skip_clip_ratio=0.018 ++algo.velocity_skip_residual_gain=0.28 \
    ++algo.velocity_skip_residual_beta=0.82 ++algo.velocity_skip_decay=8.0 \
    ++algo.velocity_skip_low_freq_ratio=1.0 ++algo.velocity_skip_min_alignment=-0.05 \
    ++algo.velocity_skip_detail_feedback=false ++algo.velocity_skip_dynamic_anchor_steps=[] \
    ++algo.velocity_skip_time_parameterization=step ++algo.velocity_skip_anchor_template=null \
    "++algo.velocity_skip_actual_steps=$schedule" ++algo.velocity_skip_strict_nfe=true \
    exp_name="$exp" ngpu=3 total_prompt_num=946 +prompt_start=0 output_base_path="$out" \
    prompt_file="$prompts" +vbench_repeat=1 +vbench_naming=False +skip_existing=True > "$logroot/$exp.log" 2>&1
  "$python" "$validator" --output-base "$out" --exp "$exp" --expected-nfe "$nfe" --expected-schedule "$schedule" --expected-kind final --expected-backbone wan --expected-count 946 --expected-population FULL946 --receipt "$prov/validation_receipt.json"
  sha256sum "$out/$exp"/*.mp4 > "$prov/output_videos.sha256"
  if [[ -d "$out/${exp}__metadata" ]]; then sha256sum "$out/${exp}__metadata"/*.json > "$prov/output_metadata.sha256"; else sha256sum "$out/$exp"/*.json > "$prov/output_metadata.sha256"; fi
  touch "$complete"
  echo "SPGS_FULL946_COMPLETE=$exp"
}

run_arm 13 "$schedule13"
run_arm 9 "$schedule9"
touch "$completeroot/generation.complete"
echo SPGS_WAN_FULL946_GENERATION_COMPLETE
