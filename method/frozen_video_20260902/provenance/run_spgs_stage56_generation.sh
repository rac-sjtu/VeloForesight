#!/usr/bin/env bash
set -Eeuo pipefail

backbone=${1:?backbone must be wan or hunyuan}
case "$backbone" in
  wan)
    model=wan14b
    model_path=/root/autodl-tmp/huggingface/hub/models--Wan-AI--Wan2.1-T2V-14B-Diffusers/snapshots/38ec498cb3208fb688890f8cc7e94ede2cbd7f68
    pipeline=wan_pipeline.py
    forward=wan_forward.py
    pipeline_sha=92b8e4521f5a71ca03b6c164c69681cfbbe61cc3b08265d964a768b84b27c075
    forward_sha=d66dd0c5f87dbac012493ffd368c4c81e9c0671cadb46ffa6240379f826e60da
    ;;
  hunyuan)
    model=hunyuan
    model_path=/root/autodl-tmp/huggingface/hub/models--hunyuanvideo-community--HunyuanVideo/snapshots/e8c2aaa66fe3742a32c11a6766aecbf07c56e773
    pipeline=hunyuan_pipeline.py
    forward=hunyuan_forward.py
    pipeline_sha=669744d094487e9b3f1b102203f255242bcabe2be945b10ac2244ab3dd3c540c
    forward_sha=acaf93b4a1af773a900c5c0a527120731865dfd79d1403705cb9aefd50ad68ea
    ;;
  *) echo "unknown backbone: $backbone" >&2; exit 2 ;;
esac

root=/root/autodl-tmp
work=$root/spgs_nfe9_13_20260902
repo=$root/VeloForesight/final_unified_global_base_20260828/full946_exec
python=/root/miniconda3/envs/spectrum/bin/python
driver=$repo/src/text_to_video_full946_indexed.py
manifest=$work/prequality/SPGS_SCHEDULES_PREQUALITY.json
authorization=$work/prequality/SPGS_STAGE56_AUTHORIZATION.json
authorization_sha=$work/prequality/SPGS_STAGE56_AUTHORIZATION.json.sha256
prompts=$root/VeloForesight_paper_closeout_20260831/manifests/PAPER_ABLATION56_PROMPTS.txt
validator=$work/scripts/validate_stage56_arm.py
out=$work/stage56/outputs
provroot=$work/stage56/provenance/$backbone
logroot=$work/stage56/logs/$backbone
completeroot=$work/stage56/complete/$backbone
mkdir -p "$out" "$provroot" "$logroot" "$completeroot"

test "$(nvidia-smi -L | wc -l)" -eq 3
test -d "$model_path"
test -f "$validator"
(cd "$(dirname "$authorization")" && sha256sum -c "$(basename "$authorization_sha")")
printf '%s  %s\n' 1c64ba5f1f28bf4bfc83132a4d0a8e449398911a17dfec0312eb5eca6c2efe93 "$manifest" | sha256sum -c -
printf '%s  %s\n' f4ddb6fd966aaaf74b2448ac859c6c6b18bf785cf706ed3fba6366c79ca0167a "$prompts" | sha256sum -c -
printf '%s  %s\n' a9204acfc1d772c6f3e4ebdcbae32d8868ba7e882ada2df0d1c87d495087135e "$driver" | sha256sum -c -
printf '%s  %s\n' "$pipeline_sha" "$repo/src/pipelines/$pipeline" | sha256sum -c -
printf '%s  %s\n' "$forward_sha" "$repo/src/pipelines/$forward" | sha256sum -c -
test "$(grep -cve '^[[:space:]]*$' "$prompts")" -eq 56
test "$($python - "$authorization" "$backbone" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
b=sys.argv[2]
pairs={(x['backbone'],x['ours_nfe'],x['spectrum_nfe']) for x in d['required_stage56_pairs']}
required={(b,9,10),(b,13,14)}
allow={f'spgs_{b}_ours_nfe9__PAPER_ABLATION56',f'spgs_{b}_ours_nfe13__PAPER_ABLATION56'}
print('PASS' if required <= pairs and allow <= set(d['new_generation_allowlist']) and d['historical_stage16_gate']['single_metric_hunyuan_stop_superseded'] else 'FAIL')
PY
)" = PASS

get_schedule() {
  local nfe=$1
  "$python" - "$manifest" "$backbone" "$nfe" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))['backbones'][sys.argv[2]]['schedules'][sys.argv[3]]['final_schedule']
print('['+','.join(map(str,x))+']')
PY
}
schedule9=$(get_schedule 9)
schedule13=$(get_schedule 13)
if [[ "$backbone" == wan ]]; then
  test "$schedule9" = '[0,1,2,3,4,7,15,27,42]'
  test "$schedule13" = '[0,1,2,3,4,6,9,12,17,23,30,38,45]'
else
  test "$schedule9" = '[0,1,2,3,4,8,18,32,45]'
  test "$schedule13" = '[0,1,2,3,4,6,10,15,21,28,35,42,47]'
fi

export HF_HOME=$root/huggingface HUGGINGFACE_HUB_CACHE=$root/huggingface/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$repo/src
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

run_arm() {
  local nfe=$1 schedule=$2
  local exp="spgs_${backbone}_ours_nfe${nfe}__PAPER_ABLATION56"
  local prov="$provroot/$exp"
  local complete="$completeroot/$exp.complete"
  mkdir -p "$prov"
  if [[ -f "$complete" ]]; then
    echo "SPGS_STAGE56_ALREADY_COMPLETE=$exp"
    return 0
  fi
  if [[ -d "$out/$exp" ]]; then
    local existing_count
    existing_count=$(find "$out/$exp" -maxdepth 1 -type f -name '*.mp4' | wc -l)
    if [[ "$existing_count" -eq 56 ]]; then
      "$python" "$validator" --output-base "$out" --exp "$exp" --expected-nfe "$nfe" --expected-schedule "$schedule" --expected-kind final --expected-backbone "$backbone" --expected-count 56 --expected-population PAPER_ABLATION56 --receipt "$prov/recovered_complete_receipt.json"
      touch "$complete"
      echo "SPGS_STAGE56_RECOVERED_COMPLETE=$exp"
      return 0
    elif [[ "$existing_count" -gt 0 ]]; then
      "$python" "$validator" --output-base "$out" --exp "$exp" --expected-nfe "$nfe" --expected-schedule "$schedule" --expected-kind final --expected-backbone "$backbone" --expected-count 56 --expected-population PAPER_ABLATION56 --allow-partial --receipt "$prov/partial_resume_receipt.json"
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
  printf 'backbone=%s\narm=ours_spgs\nactual_nfe=%s\nschedule=%s\ncore=SCCV+StateCons+CGA-B\npopulation=PAPER_ABLATION56\ncount=56\nseed=42\nquality_used_to_select_schedule=NO\nstage56_authorized=YES\nspgs_manifest_sha256=1c64ba5f1f28bf4bfc83132a4d0a8e449398911a17dfec0312eb5eca6c2efe93\n' "$backbone" "$nfe" "$schedule" > "$prov/run_config.txt"
  sha256sum "$manifest" "$authorization" "$prompts" "$driver" "$repo/src/pipelines/$pipeline" "$repo/src/pipelines/$forward" > "$prov/source_population_authorization.sha256"
  cd "$repo"
  "$python" "$driver" model="$model" "model.model_path=$model_path" algo=velocity_sccv_sf_9f_late algo.w=1.0 algo.m=4 algo.lam=0.1 \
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
    exp_name="$exp" ngpu=3 total_prompt_num=56 +prompt_start=0 output_base_path="$out" \
    prompt_file="$prompts" +vbench_repeat=1 +vbench_naming=False +skip_existing=True > "$logroot/$exp.log" 2>&1
  "$python" "$validator" --output-base "$out" --exp "$exp" --expected-nfe "$nfe" --expected-schedule "$schedule" --expected-kind final --expected-backbone "$backbone" --expected-count 56 --expected-population PAPER_ABLATION56 --receipt "$prov/validation_receipt.json"
  sha256sum "$out/$exp"/*.mp4 > "$prov/output_videos.sha256"
  if [[ -d "$out/${exp}__metadata" ]]; then sha256sum "$out/${exp}__metadata"/*.json > "$prov/output_metadata.sha256"; else sha256sum "$out/$exp"/*.json > "$prov/output_metadata.sha256"; fi
  touch "$complete"
  echo "SPGS_STAGE56_COMPLETE=$exp"
}

# Highest-priority budget first; both schedules were frozen before any quality evaluation.
run_arm 13 "$schedule13"
run_arm 9 "$schedule9"
touch "$completeroot/generation.complete"
echo "SPGS_STAGE56_${backbone^^}_GENERATION_COMPLETE"
