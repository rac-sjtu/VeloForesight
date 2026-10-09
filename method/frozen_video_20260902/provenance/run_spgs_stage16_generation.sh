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
schedule_manifest=$work/prequality/SPGS_SCHEDULES_PREQUALITY.json
prompts=$root/VeloForesight_paper_closeout_20260831/manifests/PAPER_TRACE16_PROMPTS.txt
out=$work/stage16/outputs
provroot=$work/stage16/provenance/$backbone
logroot=$work/stage16/logs/$backbone
completeroot=$work/stage16/complete/$backbone
mkdir -p "$out" "$provroot" "$logroot" "$completeroot"

test "$(nvidia-smi -L | wc -l)" -ge 3
test -d "$model_path"
test -f "$schedule_manifest"
test "$($python - "$schedule_manifest" <<'PY'
import hashlib,sys
print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())
PY
)" = 1c64ba5f1f28bf4bfc83132a4d0a8e449398911a17dfec0312eb5eca6c2efe93
test -f "$prompts"
test "$(grep -cve '^[[:space:]]*$' "$prompts")" -eq 16
printf '%s  %s\n' "$pipeline_sha" "$repo/src/pipelines/$pipeline" | sha256sum -c -
printf '%s  %s\n' "$forward_sha" "$repo/src/pipelines/$forward" | sha256sum -c -
printf '%s  %s\n' a9204acfc1d772c6f3e4ebdcbae32d8868ba7e882ada2df0d1c87d495087135e "$driver" | sha256sum -c -
printf '%s  %s\n' beb7fa1aac72c826447a1580be3371eb5b188d8dd279ee6ee6f47a00ade4e61f "$prompts" | sha256sum -c -

get_schedule() {
  local nfe=$1
  "$python" - "$schedule_manifest" "$backbone" "$nfe" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))['backbones'][sys.argv[2]]['schedules'][sys.argv[3]]['final_schedule']
print('['+','.join(map(str,x))+']')
PY
}
schedule9=$(get_schedule 9)
schedule13=$(get_schedule 13)
test "$($python - <<PY
import json
for n,s in ((9,json.loads('$schedule9')),(13,json.loads('$schedule13'))):
 assert len(s)==n and s==sorted(set(s)) and s[:5]==[0,1,2,3,4]
print('PASS')
PY
)" = PASS

export HF_HOME=$root/huggingface HUGGINGFACE_HUB_CACHE=$root/huggingface/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$repo/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

unset_velo() {
  while IFS='=' read -r name _; do [[ "$name" == VELO_* ]] && unset "$name"; done < <(env)
  return 0
}

set_final_env() {
  export VELO_FIXED_SEED=1
  export VELO_STATECONS_ENABLE=1 VELO_STATECONS_MODE=linear VELO_STATECONS_STRENGTH=0.35 VELO_STATECONS_CLIP=0.05
  export VELO_STATECONS_CGA_ENABLE=1 VELO_CGA_BOOST=0.45 VELO_CGA_DROP=0.35 VELO_CGA_MIN_GAIN=0.65 VELO_CGA_MAX_GAIN=1.40 VELO_CGA_MAX_REL=0.065 VELO_CGA_TRACE=0
  export VELO_NARROW_RAVR_ENABLE=0 VELO_TMR_ENABLE=0 VELO_TMR_TRACE_ENABLE=0 VELO_HTS_ENABLE=0 VELO_HTR_ENABLE=0 VELO_CGA_BYPASS_MOTION=0
  export VELO_UNIFIED_ANCHOR_SCHEDULE=0 VELO_UNIFIED_BASE_MOTION_ADAPTER=0 VELO_CGA_GAP_AWARE=0 VELO_CGA_BOOST_ATTEN_ENABLE=0 VELO_CGA_TAIL_AWARE=0
  export VELO_VASHRINK_ENABLE=0 VELO_CAST_ENABLE=0 VELO_SIAC_ENABLE=0 VELO_TCTR_ENABLE=0 VELO_PSTR_ENABLE=0 VELO_AGTMR_ENABLE=0 VELO_SEGTMR_ENABLE=0
}

validate_arm() {
  local arm=$1 kind=$2 nfe=$3 schedule=$4
  local args=(--arm "$out/$arm" --kind "$kind" --expected-nfe "$nfe" --receipt "$provroot/$arm/validation_receipt.json")
  [[ "$kind" == final ]] && args+=(--schedule "$schedule")
  "$python" "$work/scripts/validate_stage16_video_arm.py" "${args[@]}"
  touch "$completeroot/$arm.complete"
}

run_final() {
  local nfe=$1 schedule=$2
  local arm="spgs_${backbone}_ours_nfe${nfe}__PAPER_TRACE16"
  if [[ -f "$completeroot/$arm.complete" ]]; then echo "STAGE16_ALREADY_COMPLETE=$arm"; return; fi
  mkdir -p "$provroot/$arm"
  unset_velo; set_final_env
  env | LC_ALL=C sort > "$provroot/$arm/environment.txt"
  printf 'backbone=%s\narm=ours_spgs\nactual_nfe=%s\nschedule=%s\ncore=SCCV+StateCons+CGA-B\npopulation=PAPER_TRACE16\nseed=42\nquality_used_to_select_schedule=NO\nspgs_manifest_sha256=1c64ba5f1f28bf4bfc83132a4d0a8e449398911a17dfec0312eb5eca6c2efe93\n' "$backbone" "$nfe" "$schedule" > "$provroot/$arm/run_config.txt"
  sha256sum "$schedule_manifest" "$driver" "$repo/src/pipelines/$pipeline" "$repo/src/pipelines/$forward" "$prompts" > "$provroot/$arm/source.sha256"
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
    exp_name="$arm" ngpu=3 total_prompt_num=16 +prompt_start=0 output_base_path="$out" \
    prompt_file="$prompts" +vbench_repeat=1 +vbench_naming=False +skip_existing=True > "$logroot/$arm.log" 2>&1
  validate_arm "$arm" final "$nfe" "$schedule"
}

reuse_or_run_spectrum() {
  local nfe=$1 flex=$2
  local arm="spgs_${backbone}_spectrum_nfe${nfe}__PAPER_TRACE16"
  if [[ -f "$completeroot/$arm.complete" ]]; then echo "STAGE16_ALREADY_COMPLETE=$arm"; return; fi
  mkdir -p "$provroot/$arm"
  local source="$root/vraa_r_20260902/stage16/outputs/vraa_r_${backbone}_official_spectrum_nfe${nfe}__PAPER_TRACE16"
  local source_complete="$root/vraa_r_20260902/stage16/complete/${backbone}_official_spectrum_nfe${nfe}.complete"
  local can_reuse=0
  if [[ -f "$source_complete" && -d "$source" ]]; then
    [[ "$(find "$source" -maxdepth 1 -type f -name '*.mp4' | wc -l)" -eq 16 ]] && \
      [[ "$(find "$source" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 16 ]] && can_reuse=1
  fi
  if [[ "$can_reuse" -eq 1 ]]; then
    test ! -e "$out/$arm"
    cp -al "$source" "$out/$arm"
    printf 'reuse=YES\nsource=%s\nsource_complete=%s\nbackbone=%s\nactual_nfe=%s\nwindow_size=2\nflex_window=%s\npopulation=PAPER_TRACE16\nseed=42\n' "$source" "$source_complete" "$backbone" "$nfe" "$flex" > "$provroot/$arm/reuse_receipt.txt"
    sha256sum "$source"/*.mp4 "$source"/*.json > "$provroot/$arm/reused_source.sha256"
  else
    unset_velo
    printf 'reuse=NO\nreason=exact_compatible_source_missing\nbackbone=%s\nactual_nfe=%s\nwindow_size=2\nflex_window=%s\npopulation=PAPER_TRACE16\nseed=42\n' "$backbone" "$nfe" "$flex" > "$provroot/$arm/reuse_receipt.txt"
    cd "$repo"
    "$python" "$driver" model="$model" "model.model_path=$model_path" algo=spectrum algo.w=1.0 algo.m=4 algo.lam=0.1 \
      window_size=2 "flex_window=$flex" num_inference_steps=50 warmup_steps=5 seed=42 \
      exp_name="$arm" ngpu=3 total_prompt_num=16 +prompt_start=0 output_base_path="$out" \
      prompt_file="$prompts" +vbench_repeat=1 +vbench_naming=False +skip_existing=True > "$logroot/$arm.log" 2>&1
  fi
  validate_arm "$arm" spectrum "$nfe" ''
}

reuse_or_run_reference() {
  local arm="spgs_${backbone}_native_full50__PAPER_TRACE16"
  if [[ -f "$completeroot/$arm.complete" ]]; then echo "STAGE16_ALREADY_COMPLETE=$arm"; return; fi
  mkdir -p "$provroot/$arm"
  local source="$root/vraa_r_20260902/stage16/reference/vraa_r_${backbone}_native_full50__PAPER_TRACE16"
  local source_complete="$root/vraa_r_20260902/stage16/complete/${backbone}_native_full50_reference.complete"
  local can_reuse=0
  if [[ -f "$source_complete" && -d "$source" ]]; then
    [[ "$(find "$source" -maxdepth 1 -type f -name '*.mp4' | wc -l)" -eq 16 ]] && \
      [[ "$(find "$source" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 16 ]] && can_reuse=1
  fi
  if [[ "$can_reuse" -eq 1 ]]; then
    test ! -e "$out/$arm"
    cp -al "$source" "$out/$arm"
    printf 'reuse=YES\nsource=%s\nsource_complete=%s\nbackbone=%s\nactual_nfe=50\nmethod=nocache\npopulation=PAPER_TRACE16\nseed=42\n' "$source" "$source_complete" "$backbone" > "$provroot/$arm/reuse_receipt.txt"
    sha256sum "$source"/*.mp4 "$source"/*.json > "$provroot/$arm/reused_source.sha256"
  else
    unset_velo
    printf 'reuse=NO\nreason=exact_compatible_source_missing\nbackbone=%s\nactual_nfe=50\nmethod=nocache\npopulation=PAPER_TRACE16\nseed=42\n' "$backbone" > "$provroot/$arm/reuse_receipt.txt"
    cd "$repo"
    "$python" "$driver" model="$model" "model.model_path=$model_path" algo=nocache algo.w=1.0 algo.m=4 algo.lam=0.1 \
      window_size=1 flex_window=False num_inference_steps=50 warmup_steps=5 seed=42 \
      exp_name="$arm" ngpu=3 total_prompt_num=16 +prompt_start=0 output_base_path="$out" \
      prompt_file="$prompts" +vbench_repeat=1 +vbench_naming=False +skip_existing=True > "$logroot/$arm.log" 2>&1
  fi
  validate_arm "$arm" full50 50 ''
}

# Highest-budget pair first; schedules were frozen before this file was run.
run_final 13 "$schedule13"
reuse_or_run_spectrum 14 0.75
run_final 9 "$schedule9"
reuse_or_run_spectrum 10 3.0
reuse_or_run_reference
touch "$completeroot/generation.complete"
echo "SPGS_STAGE16_GENERATION_COMPLETE=$backbone"
