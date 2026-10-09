import hydra
import torch
import torch.multiprocessing as mp

from pipelines.hunyuan_forward import our_hunyuan_forward
from pipelines.hunyuan_pipeline import our_hunyuan_call

# =========================================================================
# 【修改1】隔离 Wan 的相关导入
# 万一 Wan 相关的 forward 也缺少 utils 依赖，直接跳过，因为你只跑 Hunyuan
# =========================================================================
try:
    from pipelines.wan_forward import our_wan_forward
    from pipelines.wan_pipeline import our_wan_call
except ImportError:
    our_wan_forward = None
    our_wan_call = None

from diffusers import HunyuanVideoPipeline, WanPipeline, AutoencoderKLWan
from diffusers.utils import logging
from diffusers.utils import export_to_video
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

# =========================================================================
# 【修改2】打桩 dss_student
# 如果找不到模块，就将 load_dss_student 赋值为 None。反正后续有 if 保护不会执行。
# =========================================================================
try:
    from dss_student import load_dss_student
except ImportError:
    load_dss_student = None

# =========================================================================
# 【修改3】打桩 utils 中缺失的函数
# 将存在的核心函数正常导入；将缺失的函数做成接受任何参数但不做任何事的空函数（pass）
# =========================================================================
try:
    from utils import set_method, set_w, set_lam, set_m
except ImportError:
    def set_method(*args, **kwargs): pass
    def set_w(*args, **kwargs): pass
    def set_lam(*args, **kwargs): pass
    def set_m(*args, **kwargs): pass

try:
    from utils import (
        set_taylor_order, set_taylor2_min_k,
        set_residual_correction, set_residual_params, set_trust_fusion_params,
    )
except ImportError:
    def set_taylor_order(*args, **kwargs): pass
    def set_taylor2_min_k(*args, **kwargs): pass
    def set_residual_correction(*args, **kwargs): pass
    def set_residual_params(*args, **kwargs): pass
    def set_trust_fusion_params(*args, **kwargs): pass

import json
import os
import time
import numpy as np
from PIL import Image
from tqdm import tqdm


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _apply_video_self_contrast(video, scale: float, box_size: int):
    """Restore low-frequency contrast without amplifying high-frequency edges."""
    scale = float(scale)
    box_size = int(box_size)
    if scale <= 1.0 or box_size <= 1:
        return video, 0.0
    start = time.perf_counter()
    from scipy.ndimage import uniform_filter

    frames_float = []
    for frame in video:
        arr = np.asarray(frame).astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        frames_float.append(arr)
    arr = np.stack(frames_float, axis=0)
    low = uniform_filter(arr, size=(1, box_size, box_size, 1), mode="nearest")
    high = arr - low
    mean = low.mean(axis=(0, 1, 2), keepdims=True)
    restored = np.clip(mean + scale * (low - mean) + high, 0.0, 1.0)
    frames = [Image.fromarray((frame * 255.0 + 0.5).astype(np.uint8)) for frame in restored]
    return frames, time.perf_counter() - start


def worker(
    rank: int,
    prompts: list,
    output_path,
    config,
):
    dtype = torch.float16 if config.model.dtype == "float16" else torch.bfloat16
    model_path = config.model.model_path
    num_inference_steps = config.num_inference_steps
    seed = config.seed
    method = config.algo.algo_name

    if config.model.model_name == 'hunyuan':
        pipeline = HunyuanVideoPipeline.from_pretrained(
            model_path,
            torch_dtype=dtype,
        )
    elif config.model.model_name == 'wan14b':
        vae = AutoencoderKLWan.from_pretrained(
            config.model.model_path, subfolder="vae", torch_dtype=torch.float32)
        flow_shift = 3.0 # 5.0 for 720P, 3.0 for 480P
        scheduler = UniPCMultistepScheduler(
            prediction_type='flow_prediction', use_flow_sigmas=True,
            num_train_timesteps=1000, flow_shift=flow_shift)
        pipeline = WanPipeline.from_pretrained(
            config.model.model_path, vae=vae, torch_dtype=dtype)
        pipeline.scheduler = scheduler
    else:
        raise NotImplementedError(f"Model {config.model.model_name} not implemented.")
    
    set_method(method)
    pipeline.transformer.flex_w = False
    if method in ['spectrum', 'sea_spectrum', 'adaptive_spectrum', 'tail_spectrum', 'residual_spectrum', 'smc_spectrum', 'seacache_spectrum', 'latent_feedback_spectrum', 'velocity_skip']:
        set_w(config.algo.w)
        set_lam(config.algo.lam)
        set_m(config.algo.m)
        set_taylor_order(config.algo.get("taylor_order", 1))
        set_taylor2_min_k(config.algo.get("taylor2_min_k", 0.0))
        set_residual_correction(method == 'residual_spectrum')
        set_trust_fusion_params(
            enabled=(method == 'smc_spectrum'),
            ratio=config.algo.get("trust_ratio", 0.08),
            min_w=config.algo.get("trust_min_w", 0.45),
            max_w=config.algo.get("trust_max_w", 1.0),
            alignment_floor=config.algo.get("trust_alignment_floor", -0.25),
        )
        set_residual_params(
            beta=config.algo.get("residual_beta", 0.7),
            gain=config.algo.get("residual_gain", 0.45),
            decay=config.algo.get("residual_decay", 8.0),
            clip_ratio=config.algo.get("residual_clip_ratio", 0.035),
            min_gap=config.algo.get("residual_min_gap", 2),
            min_alignment=config.algo.get("residual_min_alignment", -0.15),
            apply_min_gap=config.algo.get("residual_apply_min_gap", config.algo.get("residual_min_gap", 2)),
            anchor_correction=config.algo.get("residual_anchor_correction", False),
            anchor_gain=config.algo.get("residual_anchor_gain", 0.25),
        )

    # Overwrite the functions
    pipeline.transformer.__class__.num_steps = num_inference_steps
    if method == 'nocache':
        pass
    elif method in ['spectrum', 'sea_spectrum', 'adaptive_spectrum', 'tail_spectrum', 'residual_spectrum', 'smc_spectrum', 'seacache_spectrum', 'latent_feedback_spectrum', 'moba_cache', 'velocity_skip']:
        if method == 'moba_cache':
            pipeline.transformer.moba_cache = True
            pipeline.transformer.sea_spectrum = False
            pipeline.transformer.adaptive_spectrum = False
            pipeline.transformer.residual_spectrum = False
            pipeline.transformer.manual_actual_steps = None
            pipeline.transformer.manual_actual_steps_uncond = None
            pipeline.transformer.virtual_anchor_steps = None
            pipeline.transformer.partial_anchor_steps = None
            pipeline.transformer.partial_anchor_tail_blocks = 0
            pipeline.transformer.partial_anchor_blend_gain = None
            pipeline.transformer.partial_anchor_clip_ratio = None
            pipeline.transformer.guidance_residual_anchor_steps = None
            pipeline.transformer.guidance_residual_anchor_gain = None
            pipeline.transformer.guidance_residual_anchor_clip_ratio = None
            pipeline.transformer.head_virtual_anchor_steps = None
            pipeline.transformer.head_virtual_anchor_blocks = 0
            pipeline.transformer.head_virtual_anchor_gain = None
            pipeline.transformer.head_virtual_anchor_clip_ratio = None
            pipeline.transformer.dss_trace_steps = None
            pipeline.transformer.dss_trace_dir = None
            pipeline.transformer.dss_trace_role = None
            pipeline.transformer.dss_student_steps = None
            pipeline.transformer.dss_student_gain = 1.0
            pipeline.transformer.dss_student_clip_ratio = 0.05
            pipeline.transformer.dss_student_checkpoint = None
            pipeline.transformer.dss_student_cond_checkpoint = None
            pipeline.transformer.dss_student_uncond_checkpoint = None
            pipeline.transformer.latent_feedback_enabled = False
            pipeline.transformer.moba_cache_start_block = int(config.algo.get("moba_cache_start_block", 20))
            pipeline.transformer.moba_cache_threshold = float(config.algo.get("moba_cache_threshold", 0.08))
            pipeline.transformer.moba_cache_adaptive_threshold = bool(config.algo.get("moba_cache_adaptive_threshold", False))
            pipeline.transformer.moba_cache_threshold_scale = float(config.algo.get("moba_cache_threshold_scale", 1.0))
            pipeline.transformer.moba_cache_threshold_beta = float(config.algo.get("moba_cache_threshold_beta", 0.8))
            pipeline.transformer.moba_cache_threshold_max = float(config.algo.get("moba_cache_threshold_max", pipeline.transformer.moba_cache_threshold))
            pipeline.transformer.moba_cache_token_stride = int(config.algo.get("moba_cache_token_stride", 8))
            pipeline.transformer.moba_cache_max_reuse = int(config.algo.get("moba_cache_max_reuse", 4))
            pipeline.transformer.moba_cache_warmup_steps = int(config.algo.get("moba_cache_warmup_steps", config.warmup_steps))
            exact_steps = config.algo.get("moba_cache_exact_steps", None)
            pipeline.transformer.moba_cache_exact_steps = (
                {int(x) for x in exact_steps} if exact_steps is not None else set()
            )
        elif method == 'velocity_skip':
            pipeline.transformer.moba_cache = False
            pipeline.transformer.moba_cache_on_actual = False
            pipeline.transformer.seacache_spectrum = False
            pipeline.transformer.sea_spectrum = False
            pipeline.transformer.adaptive_spectrum = False
            pipeline.transformer.residual_spectrum = False
            pipeline.transformer.smc_spectrum = False
            pipeline.transformer.velocity_skip_enabled = True
            actual_steps = config.algo.get("velocity_skip_actual_steps", None)
            pipeline.transformer.velocity_skip_actual_steps = (
                {int(x) for x in actual_steps} if actual_steps is not None else set(range(num_inference_steps))
            )
            pipeline.transformer.velocity_skip_predictor = str(config.algo.get("velocity_skip_predictor", "linear"))
            pipeline.transformer.velocity_skip_blend = float(config.algo.get("velocity_skip_blend", 0.35))
            pipeline.transformer.velocity_skip_history = int(config.algo.get("velocity_skip_history", 2))
            pipeline.transformer.velocity_skip_forecast_clip_ratio = float(config.algo.get("velocity_skip_forecast_clip_ratio", 0.0))
            pipeline.transformer.velocity_skip_forecast_low_freq_ratio = float(config.algo.get("velocity_skip_forecast_low_freq_ratio", 1.0))
            pipeline.transformer.velocity_skip_curvature_gain = float(config.algo.get("velocity_skip_curvature_gain", 0.0))
            pipeline.transformer.velocity_skip_curvature_clip_ratio = float(config.algo.get("velocity_skip_curvature_clip_ratio", 0.0))
            pipeline.transformer.velocity_skip_curvature_decay = float(config.algo.get("velocity_skip_curvature_decay", 12.0))
            pipeline.transformer.velocity_skip_clip_ratio = float(config.algo.get("velocity_skip_clip_ratio", 0.025))
            pipeline.transformer.velocity_skip_residual_gain = float(config.algo.get("velocity_skip_residual_gain", 0.35))
            pipeline.transformer.velocity_skip_residual_beta = float(config.algo.get("velocity_skip_residual_beta", 0.8))
            pipeline.transformer.velocity_skip_decay = float(config.algo.get("velocity_skip_decay", 8.0))
            pipeline.transformer.velocity_skip_low_freq_ratio = float(config.algo.get("velocity_skip_low_freq_ratio", 1.0))
            pipeline.transformer.velocity_skip_min_alignment = float(config.algo.get("velocity_skip_min_alignment", -0.05))
            pipeline.transformer.velocity_skip_detail_feedback = bool(config.algo.get("velocity_skip_detail_feedback", False))
            pipeline.transformer.velocity_skip_detail_freq_ratio = float(config.algo.get("velocity_skip_detail_freq_ratio", 0.65))
            pipeline.transformer.velocity_skip_detail_gain = float(config.algo.get("velocity_skip_detail_gain", 0.18))
            pipeline.transformer.velocity_skip_detail_clip_ratio = float(config.algo.get("velocity_skip_detail_clip_ratio", 0.006))
            pipeline.transformer.velocity_skip_detail_beta = float(config.algo.get("velocity_skip_detail_beta", pipeline.transformer.velocity_skip_residual_beta))
            pipeline.transformer.velocity_skip_detail_decay = float(config.algo.get("velocity_skip_detail_decay", 6.0))
            pipeline.transformer.velocity_skip_detail_min_alignment = float(config.algo.get("velocity_skip_detail_min_alignment", pipeline.transformer.velocity_skip_min_alignment))
            dynamic_anchor_steps = config.algo.get("velocity_skip_dynamic_anchor_steps", None)
            pipeline.transformer.velocity_skip_dynamic_anchor_steps = (
                {int(x) for x in dynamic_anchor_steps} if dynamic_anchor_steps is not None else set()
            )
            pipeline.transformer.velocity_skip_dynamic_anchor_max_reliability = float(config.algo.get("velocity_skip_dynamic_anchor_max_reliability", 0.0))
            pipeline.transformer.velocity_skip_dynamic_anchor_min_residual_rel = float(config.algo.get("velocity_skip_dynamic_anchor_min_residual_rel", 0.0))
            pipeline.transformer.velocity_skip_dynamic_anchor_min_gap = int(config.algo.get("velocity_skip_dynamic_anchor_min_gap", 8))
            pipeline.transformer.velocity_skip_dynamic_anchor_min_calibrations = int(config.algo.get("velocity_skip_dynamic_anchor_min_calibrations", 4))
            pipeline.transformer.velocity_skip_trace_mode = str(config.algo.get("velocity_skip_trace_mode", "summary"))
            # Transformer calls only happen on anchor steps; when called, force a full forward rather than Spectrum feature prediction.
            pipeline.transformer.manual_actual_steps = set(range(num_inference_steps + 1))
            pipeline.transformer.manual_actual_steps_uncond = set(range(num_inference_steps + 1))
            pipeline.transformer.virtual_anchor_steps = None
            pipeline.transformer.partial_anchor_steps = None
            pipeline.transformer.partial_anchor_tail_blocks = 0
            pipeline.transformer.partial_anchor_blend_gain = None
            pipeline.transformer.partial_anchor_clip_ratio = None
            pipeline.transformer.guidance_residual_anchor_steps = None
            pipeline.transformer.guidance_residual_anchor_gain = None
            pipeline.transformer.guidance_residual_anchor_clip_ratio = None
            pipeline.transformer.head_virtual_anchor_steps = None
            pipeline.transformer.head_virtual_anchor_blocks = 0
            pipeline.transformer.head_virtual_anchor_gain = None
            pipeline.transformer.head_virtual_anchor_clip_ratio = None
            pipeline.transformer.dss_trace_steps = None
            pipeline.transformer.dss_trace_dir = None
            pipeline.transformer.dss_trace_role = None
            pipeline.transformer.dss_student_steps = None
            pipeline.transformer.dss_student_gain = 1.0
            pipeline.transformer.dss_student_clip_ratio = 0.05
            pipeline.transformer.dss_student_checkpoint = None
            pipeline.transformer.dss_student_cond_checkpoint = None
            pipeline.transformer.dss_student_uncond_checkpoint = None
            pipeline.transformer.latent_feedback_enabled = bool(config.algo.get("latent_feedback", False))
            pipeline.transformer.latent_feedback_gain = float(config.algo.get("latent_feedback_gain", 0.35))
            pipeline.transformer.latent_feedback_beta = float(config.algo.get("latent_feedback_beta", 0.75))
            pipeline.transformer.latent_feedback_clip_ratio = float(config.algo.get("latent_feedback_clip_ratio", 0.025))
            pipeline.transformer.latent_feedback_low_freq_ratio = float(config.algo.get("latent_feedback_low_freq_ratio", 0.25))
            pipeline.transformer.latent_feedback_min_gap = int(config.algo.get("latent_feedback_min_gap", 1))
            pipeline.transformer.latent_feedback_decay = float(config.algo.get("latent_feedback_decay", 8.0))
            pipeline.transformer.latent_feedback_min_alignment = float(config.algo.get("latent_feedback_min_alignment", -0.05))
            pipeline.transformer.latent_feedback_trace_mode = str(config.algo.get("latent_feedback_trace_mode", "summary"))
        elif method == 'sea_spectrum':
            pipeline.transformer.sea_spectrum = True
            pipeline.transformer.sea_low_freq_ratio = float(config.algo.sea_low_freq_ratio)
            pipeline.transformer.sea_beta = float(config.algo.sea_beta)
            pipeline.transformer.sea_threshold = float(config.algo.sea_threshold)
            pipeline.transformer.sea_min_gap = int(config.algo.sea_min_gap)
            pipeline.transformer.sea_max_gap = int(config.algo.sea_max_gap)
            pipeline.transformer.sea_target_forwards = int(config.algo.sea_target_forwards)
            sea_terminal_steps = config.algo.get("sea_terminal_steps", None)
            pipeline.transformer.sea_terminal_steps = (
                {int(x) for x in sea_terminal_steps} if sea_terminal_steps is not None else set()
            )
        else:
            pipeline.transformer.moba_cache = False
            pipeline.transformer.velocity_skip_enabled = False
            pipeline.transformer.seacache_spectrum = method == 'seacache_spectrum'
            if getattr(pipeline.transformer, "seacache_spectrum", False):
                pipeline.transformer.seacache_scheduler = pipeline.scheduler
                pipeline.transformer.seacache_threshold = float(config.algo.get("seacache_threshold", 0.2))
                pipeline.transformer.seacache_ret_steps = int(config.algo.get("seacache_ret_steps", config.warmup_steps))
                pipeline.transformer.seacache_cutoff_steps = int(config.algo.get("seacache_cutoff_steps", num_inference_steps))
                exact_steps = config.algo.get("seacache_exact_steps", None)
                pipeline.transformer.seacache_exact_steps = (
                    {int(x) for x in exact_steps} if exact_steps is not None else set()
                )
                pipeline.transformer.seacache_channel_stride = int(config.algo.get("seacache_channel_stride", 64))
                pipeline.transformer.seacache_power_exp = float(config.algo.get("seacache_power_exp", 3.0))
                pipeline.transformer.seacache_reuse_mode = str(config.algo.get("seacache_reuse_mode", "full"))
                pipeline.transformer.seacache_tail_start_block = int(config.algo.get("seacache_tail_start_block", 20))
                pipeline.transformer.seacache_branch_mode = str(config.algo.get("seacache_branch_mode", "both"))
                pipeline.transformer.seacache_residual_forecast = bool(config.algo.get("seacache_residual_forecast", False))
                pipeline.transformer.seacache_residual_forecast_gain = float(config.algo.get("seacache_residual_forecast_gain", 0.5))
                pipeline.transformer.seacache_residual_forecast_clip_ratio = float(config.algo.get("seacache_residual_forecast_clip_ratio", 0.04))
                pipeline.transformer.seacache_residual_forecast_max_k = float(config.algo.get("seacache_residual_forecast_max_k", 1.0))
                pipeline.transformer.seacache_cfg_balance = bool(config.algo.get("seacache_cfg_balance", False))
                pipeline.transformer.seacache_cfg_balance_blend = float(config.algo.get("seacache_cfg_balance_blend", 0.5))
            else:
                pipeline.transformer.seacache_spectrum = False
            pipeline.transformer.moba_cache_on_actual = method == 'smc_spectrum'
            pipeline.transformer.smc_spectrum = method == 'smc_spectrum'
            if getattr(pipeline.transformer, "moba_cache_on_actual", False):
                pipeline.transformer.moba_cache_start_block = int(config.algo.get("moba_cache_start_block", 30))
                pipeline.transformer.moba_cache_threshold = float(config.algo.get("moba_cache_threshold", 0.08))
                pipeline.transformer.moba_cache_adaptive_threshold = bool(config.algo.get("moba_cache_adaptive_threshold", False))
                pipeline.transformer.moba_cache_threshold_scale = float(config.algo.get("moba_cache_threshold_scale", 1.0))
                pipeline.transformer.moba_cache_threshold_beta = float(config.algo.get("moba_cache_threshold_beta", 0.8))
                pipeline.transformer.moba_cache_threshold_max = float(config.algo.get("moba_cache_threshold_max", pipeline.transformer.moba_cache_threshold))
                pipeline.transformer.moba_cache_token_stride = int(config.algo.get("moba_cache_token_stride", 8))
                pipeline.transformer.moba_cache_max_reuse = int(config.algo.get("moba_cache_max_reuse", 1))
                pipeline.transformer.moba_cache_warmup_steps = int(config.algo.get("moba_cache_warmup_steps", config.warmup_steps))
                exact_steps = config.algo.get("moba_cache_exact_steps", None)
                pipeline.transformer.moba_cache_exact_steps = (
                    {int(x) for x in exact_steps} if exact_steps is not None else set()
                )
            else:
                pipeline.transformer.moba_cache_on_actual = False
            pipeline.transformer.sea_spectrum = False
            pipeline.transformer.adaptive_spectrum = method == 'adaptive_spectrum'
            pipeline.transformer.residual_spectrum = method == 'residual_spectrum'
            if method in ['tail_spectrum', 'residual_spectrum']:
                pipeline.transformer.manual_actual_steps = {int(x) for x in config.algo.manual_actual_steps}
                manual_uncond = config.algo.get("manual_actual_steps_uncond", None)
                pipeline.transformer.manual_actual_steps_uncond = (
                    {int(x) for x in manual_uncond} if manual_uncond is not None else None
                )
            else:
                pipeline.transformer.manual_actual_steps = None
                pipeline.transformer.manual_actual_steps_uncond = None
            virtual_anchor_steps = config.algo.get("virtual_anchor_steps", None)
            pipeline.transformer.virtual_anchor_steps = (
                {int(x) for x in virtual_anchor_steps} if virtual_anchor_steps is not None else None
            )
            partial_anchor_steps = config.algo.get("partial_anchor_steps", None)
            pipeline.transformer.partial_anchor_steps = (
                {int(x) for x in partial_anchor_steps} if partial_anchor_steps is not None else None
            )
            pipeline.transformer.partial_anchor_tail_blocks = int(config.algo.get("partial_anchor_tail_blocks", 0))
            pipeline.transformer.partial_anchor_blend_gain = config.algo.get("partial_anchor_blend_gain", None)
            pipeline.transformer.partial_anchor_clip_ratio = config.algo.get("partial_anchor_clip_ratio", None)
            guidance_anchor_steps = config.algo.get("guidance_residual_anchor_steps", None)
            pipeline.transformer.guidance_residual_anchor_steps = (
                {int(x) for x in guidance_anchor_steps} if guidance_anchor_steps is not None else None
            )
            pipeline.transformer.guidance_residual_anchor_gain = config.algo.get("guidance_residual_anchor_gain", None)
            pipeline.transformer.guidance_residual_anchor_clip_ratio = config.algo.get("guidance_residual_anchor_clip_ratio", None)
            head_anchor_steps = config.algo.get("head_virtual_anchor_steps", None)
            pipeline.transformer.head_virtual_anchor_steps = (
                {int(x) for x in head_anchor_steps} if head_anchor_steps is not None else None
            )
            pipeline.transformer.head_virtual_anchor_blocks = int(config.algo.get("head_virtual_anchor_blocks", 0))
            pipeline.transformer.head_virtual_anchor_gain = config.algo.get("head_virtual_anchor_gain", None)
            pipeline.transformer.head_virtual_anchor_clip_ratio = config.algo.get("head_virtual_anchor_clip_ratio", None)
            dss_trace_steps = config.algo.get("dss_trace_steps", None)
            pipeline.transformer.dss_trace_steps = (
                {int(x) for x in dss_trace_steps} if dss_trace_steps is not None else None
            )
            pipeline.transformer.dss_trace_dir = config.algo.get("dss_trace_dir", None)
            pipeline.transformer.dss_trace_role = config.algo.get("dss_trace_role", None)
            dss_student_steps = config.algo.get("dss_student_steps", None)
            pipeline.transformer.dss_student_steps = (
                {int(x) for x in dss_student_steps} if dss_student_steps is not None else None
            )
            pipeline.transformer.dss_student_gain = float(config.algo.get("dss_student_gain", 1.0))
            pipeline.transformer.dss_student_clip_ratio = float(config.algo.get("dss_student_clip_ratio", 0.05))
            pipeline.transformer.dss_student_checkpoint = config.algo.get("dss_student_checkpoint", None)
            pipeline.transformer.dss_student_cond_checkpoint = config.algo.get("dss_student_cond_checkpoint", None)
            pipeline.transformer.dss_student_uncond_checkpoint = config.algo.get("dss_student_uncond_checkpoint", None)
            pipeline.transformer.latent_feedback_enabled = bool(config.algo.get("latent_feedback", False))
            pipeline.transformer.latent_feedback_gain = float(config.algo.get("latent_feedback_gain", 0.35))
            pipeline.transformer.latent_feedback_beta = float(config.algo.get("latent_feedback_beta", 0.75))
            pipeline.transformer.latent_feedback_clip_ratio = float(config.algo.get("latent_feedback_clip_ratio", 0.025))
            pipeline.transformer.latent_feedback_low_freq_ratio = float(config.algo.get("latent_feedback_low_freq_ratio", 0.25))
            pipeline.transformer.latent_feedback_min_gap = int(config.algo.get("latent_feedback_min_gap", 1))
            pipeline.transformer.latent_feedback_decay = float(config.algo.get("latent_feedback_decay", 8.0))
            pipeline.transformer.latent_feedback_min_alignment = float(config.algo.get("latent_feedback_min_alignment", -0.05))
            pipeline.transformer.latent_feedback_trace_mode = str(config.algo.get("latent_feedback_trace_mode", "full"))
        if config.model.model_name == 'hunyuan':
            pipeline.__class__.__call__ = our_hunyuan_call
            pipeline.transformer.__class__.forward = our_hunyuan_forward
        elif config.model.model_name == 'wan14b':
            pipeline.__class__.__call__ = our_wan_call
            pipeline.transformer.__class__.forward = our_wan_forward
        else:
            raise NotImplementedError(f"Model {config.model.model_name} not implemented.")
        pipeline.transformer.cnt = 0
        pipeline.transformer.num_consecutive_cached_steps = 0
        pipeline.transformer.num_steps = num_inference_steps

        # ==========================================
        # 🔥 [极客爆改] 强行劫持 Spectrum 的跳步逻辑
        # ==========================================
        # 借用配置里的 actual_steps，如果存在，就强行注入一个集合
        actual_steps = config.algo.get("velocity_skip_actual_steps", None)
        
        if actual_steps is not None:
            # 模式 A：硬编码锁死步数（做对比实验用）
            pipeline.transformer.spectrum_actual_steps = {int(x) for x in actual_steps}
            print(f"🚀 [警告] Spectrum 已被硬编码接管！将在以下步数执行 DiT: {actual_steps}")
            # 这里随便给个安全的默认值防止底层报错
            pipeline.transformer.window_size = 1 
            pipeline.transformer.curr_ws = 1
        else:
            # 模式 B：原来原汁原味的动态 Window 模式
            pipeline.transformer.spectrum_actual_steps = None # 标记为空
            pipeline.transformer.warmup_steps = config.warmup_steps
            if config.window_size is not None:
                pipeline.transformer.window_size = config.window_size
                pipeline.transformer.curr_ws = config.window_size
                pipeline.transformer.flex_window = config.flex_window
        
        if config.model.model_name == 'wan14b':
            pipeline.transformer.cnt_uncond = 0
            pipeline.transformer.num_consecutive_cached_steps_uncond = 0
            if config.window_size is not None:
                pipeline.transformer.curr_ws_uncond = config.window_size
    else:
        raise NotImplementedError(f"Method {method} not implemented.")

    pipeline.to(f"cuda:{rank}")

    dss_ckpt = None
    dss_cond_ckpt = None
    dss_uncond_ckpt = None
    if hasattr(config, 'algo'):
        dss_ckpt = config.algo.get("dss_student_checkpoint", None)
        dss_cond_ckpt = config.algo.get("dss_student_cond_checkpoint", None)
        dss_uncond_ckpt = config.algo.get("dss_student_uncond_checkpoint", None)
    if dss_ckpt is not None and load_dss_student is not None:
        pipeline.transformer.dss_student = load_dss_student(
            str(dss_ckpt), torch.device(f"cuda:{rank}"), dtype=torch.float32
        )
    else:
        pipeline.transformer.dss_student = None
    if dss_cond_ckpt is not None and load_dss_student is not None:
        pipeline.transformer.dss_student_cond = load_dss_student(
            str(dss_cond_ckpt), torch.device(f"cuda:{rank}"), dtype=torch.float32
        )
    else:
        pipeline.transformer.dss_student_cond = None
    if dss_uncond_ckpt is not None and load_dss_student is not None:
        pipeline.transformer.dss_student_uncond = load_dss_student(
            str(dss_uncond_ckpt), torch.device(f"cuda:{rank}"), dtype=torch.float32
        )
    else:
        pipeline.transformer.dss_student_uncond = None

    if hasattr(pipeline.vae, "enable_slicing"):
        pipeline.vae.enable_slicing()
    if hasattr(pipeline.vae, "enable_tiling"):
        pipeline.vae.enable_tiling()

    repeat_count = int(config.get("vbench_repeat", 1))
    vbench_naming = bool(config.get("vbench_naming", False))
    skip_existing = bool(config.get("skip_existing", True))
    trajectory_trace_root = os.environ.get("VELO_TRAJECTORY_TRACE_DIR", "").strip()
    metadata_output_path = output_path
    if vbench_naming:
        # VBench standard mode infers the video extension from os.listdir()[0];
        # keep sidecar JSON outside the video directory so it only sees videos.
        metadata_output_path = f"{output_path}__metadata"
        os.makedirs(metadata_output_path, exist_ok=True)

    for idx, prompt_item in tqdm(
        enumerate(prompts), total=len(prompts), desc=f"Rank {rank}"
    ):
        if isinstance(prompt_item, (list, tuple)):
            prompt_index, prompt = prompt_item
        else:
            prompt_index, prompt = idx, prompt_item

        for repeat_idx in range(repeat_count):
            if vbench_naming:
                cur_name = f"{prompt}-{repeat_idx}"
                if os.environ.get("VELO_FIXED_SEED", "0") == "1":
                    cur_seed = int(seed)
                else:
                    cur_seed = int(seed) + int(prompt_index) * repeat_count + repeat_idx
            else:
                cur_name = prompt.replace(" ", "_").replace(".", "_")
                cur_name = cur_name[:50]  # limit length
                cur_name = f"{int(prompt_index):04d}__{cur_name}"
                cur_seed = int(seed)

            cur_output_path = os.path.join(output_path, cur_name)
            cur_metadata_path = os.path.join(metadata_output_path, cur_name)
            mp4_path = f"{cur_output_path}.mp4"
            json_path = f"{cur_metadata_path}.json"
            trajectory_prompt_dir = (
                os.path.join(trajectory_trace_root, cur_name)
                if trajectory_trace_root else None
            )
            trajectory_complete = (
                os.path.join(trajectory_prompt_dir, "trajectory.complete")
                if trajectory_prompt_dir else None
            )
            output_is_complete = (
                os.path.exists(trajectory_complete)
                if trajectory_complete else os.path.exists(mp4_path)
            )
            if skip_existing and output_is_complete and os.path.exists(json_path):
                print(f"skip existing {cur_output_path}")
                continue

            pipeline.transformer.actual_forward_counter = 0
            pipeline.transformer.actual_forward_counter_uncond = 0
            if (
                getattr(pipeline.transformer, "moba_cache", False)
                or getattr(pipeline.transformer, "moba_cache_on_actual", False)
                or getattr(pipeline.transformer, "seacache_spectrum", False)
            ):
                pipeline.transformer.moba_cache_trace = []
                pipeline.transformer.moba_cache_trace_uncond = []
                pipeline.transformer.moba_cache_skipped_blocks = 0
                pipeline.transformer.moba_cache_skipped_blocks_uncond = 0
                pipeline.transformer.moba_cache_updated_steps = []
                pipeline.transformer.moba_cache_updated_steps_uncond = []
                pipeline.transformer.seacache_trace = []
                pipeline.transformer.seacache_trace_uncond = []
                pipeline.transformer.seacache_skipped_blocks = 0
                pipeline.transformer.seacache_skipped_blocks_uncond = 0
                pipeline.transformer.seacache_updated_steps = []
                pipeline.transformer.seacache_updated_steps_uncond = []
            if method == 'sea_spectrum':
                pipeline.transformer.sea_prev_proxy = None
                pipeline.transformer.sea_prev_proxy_uncond = None
                pipeline.transformer.sea_score_ema = None
                pipeline.transformer.sea_score_ema_uncond = None
                pipeline.transformer.sea_actual_steps = []
                pipeline.transformer.sea_actual_steps_uncond = []
                pipeline.transformer.sea_score_trace = []
                pipeline.transformer.sea_score_trace_uncond = []
            if method == 'adaptive_spectrum':
                pipeline.transformer.last_adaptive_weight_trace = []
            if method == 'smc_spectrum':
                pipeline.transformer.last_trust_trace = []
            if method == 'residual_spectrum':
                pipeline.transformer.last_residual_trace = []
            if method in ['tail_spectrum', 'residual_spectrum']:
                pipeline.transformer.tail_actual_steps = []
                pipeline.transformer.tail_actual_steps_uncond = []
            if hasattr(pipeline.transformer, 'virtual_anchor_steps'):
                pipeline.transformer.virtual_anchor_steps_taken = []
                pipeline.transformer.virtual_anchor_steps_uncond = []
            if hasattr(pipeline.transformer, 'partial_anchor_steps'):
                pipeline.transformer.partial_anchor_steps_taken = []
                pipeline.transformer.partial_anchor_steps_uncond = []
            if hasattr(pipeline.transformer, 'guidance_residual_anchor_steps'):
                pipeline.transformer.guidance_residual_cache = {"cache": {}}
                pipeline.transformer.guidance_residual_anchor_steps_taken = []
            if hasattr(pipeline.transformer, 'head_virtual_anchor_steps'):
                pipeline.transformer.head_virtual_anchor_steps_taken = []
                pipeline.transformer.head_virtual_anchor_steps_uncond = []
            if hasattr(pipeline.transformer, 'dss_student_steps'):
                pipeline.transformer.dss_student_steps_taken = []
                pipeline.transformer.dss_student_steps_uncond = []
                pipeline.transformer.dss_student_time = 0.0
                pipeline.transformer.dss_student_time_uncond = 0.0
            if getattr(pipeline.transformer, "latent_feedback_enabled", False):
                pipeline.transformer.latent_feedback_state = {
                    "history": [],
                    "residual_ema": None,
                    "reliability": 0.0,
                    "last_actual_step": None,
                    "apply_count": 0,
                    "calibrate_count": 0,
                }
                pipeline.transformer.latent_feedback_trace = []
            if getattr(pipeline.transformer, "velocity_skip_enabled", False):
                pipeline.transformer.velocity_skip_state = {
                    "history": [],
                    "residual_ema": None,
                    "reliability": 0.0,
                    "last_actual_step": None,
                    "actual_steps": [],
                    "skipped_steps": [],
                    "apply_count": 0,
                    "calibrate_count": 0,
                }
                pipeline.transformer.velocity_skip_trace = []
            if hasattr(pipeline.transformer, 'dss_trace_dir'):
                pipeline.transformer.dss_trace_context = {
                    "name": cur_name,
                    "prompt": prompt,
                    "prompt_index": int(prompt_index),
                    "repeat_index": int(repeat_idx),
                    "seed": int(cur_seed),
                }


            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            trajectory_steps = []
            if trajectory_prompt_dir:
                os.makedirs(trajectory_prompt_dir, exist_ok=True)

                def trajectory_callback(pipe, step_index, timestep, callback_kwargs):
                    latent = callback_kwargs["latents"].detach().to("cpu").contiguous()
                    step_path = os.path.join(
                        trajectory_prompt_dir,
                        f"step_{int(step_index):02d}.pt",
                    )
                    tmp_path = f"{step_path}.tmp"
                    torch.save(
                        {
                            "step_index": int(step_index),
                            "timestep": float(timestep.detach().float().cpu().item())
                            if torch.is_tensor(timestep) else float(timestep),
                            "latent": latent,
                        },
                        tmp_path,
                    )
                    os.replace(tmp_path, step_path)
                    trajectory_steps.append(
                        {
                            "step_index": int(step_index),
                            "timestep": float(timestep.detach().float().cpu().item())
                            if torch.is_tensor(timestep) else float(timestep),
                            "file": os.path.basename(step_path),
                            "shape": list(latent.shape),
                            "dtype": str(latent.dtype),
                        }
                    )
                    return callback_kwargs

            start.record()

            pipeline_kwargs = {}
            if trajectory_prompt_dir:
                pipeline_kwargs.update(
                    output_type="latent",
                    callback_on_step_end=trajectory_callback,
                    callback_on_step_end_tensor_inputs=["latents"],
                )

            video = pipeline(
                prompt,
                height=config.model.height,
                width=config.model.width,
                num_frames=config.model.num_frames,
                guidance_scale=config.model.guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=torch.Generator().manual_seed(cur_seed),
                **pipeline_kwargs,
                ).frames[0]

            end.record()
            torch.cuda.synchronize()

            elapsed_time = start.elapsed_time(end) * 1e-3
            video_self_contrast_time = 0.0
            if bool(config.algo.get("video_self_contrast", False)):
                video, video_self_contrast_time = _apply_video_self_contrast(
                    video,
                    float(config.algo.get("video_self_contrast_scale", 1.0)),
                    int(config.algo.get("video_self_contrast_box", 5)),
                )
                elapsed_time += video_self_contrast_time

            if trajectory_prompt_dir:
                if len(trajectory_steps) != int(num_inference_steps):
                    raise RuntimeError(
                        f"latent trajectory length mismatch: expected {num_inference_steps}, "
                        f"got {len(trajectory_steps)}"
                    )
                with open(os.path.join(trajectory_prompt_dir, "trajectory_manifest.json"), "w") as f:
                    json.dump(
                        {
                            "prompt": prompt,
                            "prompt_index": int(prompt_index),
                            "repeat_index": int(repeat_idx),
                            "seed": int(cur_seed),
                            "num_scheduler_steps": int(num_inference_steps),
                            "observer_only": True,
                            "quality_evaluation": False,
                            "steps": trajectory_steps,
                        },
                        f,
                        indent=2,
                    )
                with open(trajectory_complete, "w") as f:
                    f.write("PASS\n")
            else:
                export_to_video(video, mp4_path, fps=config.model.fps)

            adaptive_weight_trace = None
            if method == 'adaptive_spectrum' and hasattr(pipeline.transformer, 'last_adaptive_weight_trace'):
                adaptive_weight_trace = pipeline.transformer.last_adaptive_weight_trace
            residual_trace = None
            if method == 'residual_spectrum' and hasattr(pipeline.transformer, 'last_residual_trace'):
                residual_trace = pipeline.transformer.last_residual_trace
            trust_trace = None
            if method == 'smc_spectrum' and hasattr(pipeline.transformer, 'last_trust_trace'):
                trust_trace = pipeline.transformer.last_trust_trace
            latent_feedback_state = getattr(pipeline.transformer, "latent_feedback_state", {}) or {}
            velocity_skip_state = getattr(pipeline.transformer, "velocity_skip_state", {}) or {}
            moba_cache_num_blocks = len(pipeline.transformer.blocks) if hasattr(pipeline.transformer, 'blocks') else None
            moba_cache_exact_block_count = None
            moba_cache_executed_block_count = None
            moba_cache_block_compute_ratio = None
            if (
                getattr(pipeline.transformer, "moba_cache", False)
                or getattr(pipeline.transformer, "moba_cache_on_actual", False)
                or getattr(pipeline.transformer, "seacache_spectrum", False)
            ) and moba_cache_num_blocks is not None:
                cond_count = int(getattr(pipeline.transformer, 'actual_forward_counter', 0) or 0)
                uncond_count = int(getattr(pipeline.transformer, 'actual_forward_counter_uncond', 0) or 0)
                skipped = int(getattr(pipeline.transformer, 'moba_cache_skipped_blocks', 0) or 0)
                skipped += int(getattr(pipeline.transformer, 'moba_cache_skipped_blocks_uncond', 0) or 0)
                skipped += int(getattr(pipeline.transformer, 'seacache_skipped_blocks', 0) or 0)
                skipped += int(getattr(pipeline.transformer, 'seacache_skipped_blocks_uncond', 0) or 0)
                moba_cache_exact_block_count = (cond_count + uncond_count) * int(moba_cache_num_blocks)
                moba_cache_executed_block_count = moba_cache_exact_block_count - skipped
                if moba_cache_exact_block_count > 0:
                    moba_cache_block_compute_ratio = moba_cache_executed_block_count / moba_cache_exact_block_count

            stats = {
                "time": elapsed_time,
                "trajectory_trace_dir": trajectory_prompt_dir,
                "trajectory_step_count": len(trajectory_steps),
                "trajectory_observer_only": bool(trajectory_prompt_dir),
                "prompt": prompt,
                "prompt_index": int(prompt_index),
                "repeat_index": int(repeat_idx),
                "seed": int(cur_seed),
                "actual_forward_count": pipeline.transformer.actual_forward_counter if hasattr(
                    pipeline.transformer, 'actual_forward_counter') else None,
                "window_size": pipeline.transformer.window_size if hasattr(
                    pipeline.transformer, 'window_size') else None,
                "flex_window": pipeline.transformer.flex_window if hasattr(
                    pipeline.transformer, 'flex_window') else None,
                "w": config.algo.w if hasattr(config.algo, 'w') else None,
                "lam": config.algo.lam if hasattr(config.algo, 'lam') else None,
                "taylor_order": config.algo.get("taylor_order", 1) if hasattr(config, 'algo') else None,
                "taylor2_min_k": config.algo.get("taylor2_min_k", 0.0) if hasattr(config, 'algo') else None,
                "method": method,
                "sea_target_forwards": config.algo.sea_target_forwards if hasattr(config.algo, 'sea_target_forwards') else None,
                "sea_threshold": config.algo.sea_threshold if hasattr(config.algo, 'sea_threshold') else None,
                "sea_low_freq_ratio": config.algo.sea_low_freq_ratio if hasattr(config.algo, 'sea_low_freq_ratio') else None,
                "sea_actual_steps": pipeline.transformer.sea_actual_steps if hasattr(pipeline.transformer, 'sea_actual_steps') else None,
                "sea_actual_steps_uncond": pipeline.transformer.sea_actual_steps_uncond if hasattr(pipeline.transformer, 'sea_actual_steps_uncond') else None,
                "sea_terminal_steps": sorted(list(pipeline.transformer.sea_terminal_steps)) if hasattr(pipeline.transformer, 'sea_terminal_steps') and pipeline.transformer.sea_terminal_steps is not None else None,
                "sea_score_trace": pipeline.transformer.sea_score_trace if hasattr(pipeline.transformer, 'sea_score_trace') else None,
                "adaptive_weight_trace": adaptive_weight_trace,
                "trust_trace": trust_trace,
                "residual_trace": residual_trace,
                "residual_gain": config.algo.get("residual_gain", None) if hasattr(config, 'algo') else None,
                "residual_clip_ratio": config.algo.get("residual_clip_ratio", None) if hasattr(config, 'algo') else None,
                "residual_beta": config.algo.get("residual_beta", None) if hasattr(config, 'algo') else None,
                "residual_apply_min_gap": config.algo.get("residual_apply_min_gap", None) if hasattr(config, 'algo') else None,
                "residual_anchor_correction": config.algo.get("residual_anchor_correction", None) if hasattr(config, 'algo') else None,
                "residual_anchor_gain": config.algo.get("residual_anchor_gain", None) if hasattr(config, 'algo') else None,
                "tail_actual_steps": pipeline.transformer.tail_actual_steps if hasattr(pipeline.transformer, 'tail_actual_steps') else None,
                "tail_actual_steps_uncond": pipeline.transformer.tail_actual_steps_uncond if hasattr(pipeline.transformer, 'tail_actual_steps_uncond') else None,
                "actual_forward_count_uncond": pipeline.transformer.actual_forward_counter_uncond if hasattr(pipeline.transformer, 'actual_forward_counter_uncond') else None,
                "virtual_anchor_steps": sorted(list(pipeline.transformer.virtual_anchor_steps)) if hasattr(pipeline.transformer, 'virtual_anchor_steps') and pipeline.transformer.virtual_anchor_steps is not None else None,
                "virtual_anchor_steps_taken": pipeline.transformer.virtual_anchor_steps_taken if hasattr(pipeline.transformer, 'virtual_anchor_steps_taken') else None,
                "partial_anchor_steps": sorted(list(pipeline.transformer.partial_anchor_steps)) if hasattr(pipeline.transformer, 'partial_anchor_steps') and pipeline.transformer.partial_anchor_steps is not None else None,
                "partial_anchor_steps_taken": pipeline.transformer.partial_anchor_steps_taken if hasattr(pipeline.transformer, 'partial_anchor_steps_taken') else None,
                "partial_anchor_tail_blocks": pipeline.transformer.partial_anchor_tail_blocks if hasattr(pipeline.transformer, 'partial_anchor_tail_blocks') else None,
                "partial_anchor_blend_gain": pipeline.transformer.partial_anchor_blend_gain if hasattr(pipeline.transformer, 'partial_anchor_blend_gain') else None,
                "partial_anchor_clip_ratio": pipeline.transformer.partial_anchor_clip_ratio if hasattr(pipeline.transformer, 'partial_anchor_clip_ratio') else None,
                "manual_actual_steps_uncond": sorted(list(pipeline.transformer.manual_actual_steps_uncond)) if hasattr(pipeline.transformer, 'manual_actual_steps_uncond') and pipeline.transformer.manual_actual_steps_uncond is not None else None,
                "guidance_residual_anchor_steps": sorted(list(pipeline.transformer.guidance_residual_anchor_steps)) if hasattr(pipeline.transformer, 'guidance_residual_anchor_steps') and pipeline.transformer.guidance_residual_anchor_steps is not None else None,
                "guidance_residual_anchor_steps_taken": pipeline.transformer.guidance_residual_anchor_steps_taken if hasattr(pipeline.transformer, 'guidance_residual_anchor_steps_taken') else None,
                "guidance_residual_anchor_gain": pipeline.transformer.guidance_residual_anchor_gain if hasattr(pipeline.transformer, 'guidance_residual_anchor_gain') else None,
                "guidance_residual_anchor_clip_ratio": pipeline.transformer.guidance_residual_anchor_clip_ratio if hasattr(pipeline.transformer, 'guidance_residual_anchor_clip_ratio') else None,
                "head_virtual_anchor_steps": sorted(list(pipeline.transformer.head_virtual_anchor_steps)) if hasattr(pipeline.transformer, 'head_virtual_anchor_steps') and pipeline.transformer.head_virtual_anchor_steps is not None else None,
                "head_virtual_anchor_steps_taken": pipeline.transformer.head_virtual_anchor_steps_taken if hasattr(pipeline.transformer, 'head_virtual_anchor_steps_taken') else None,
                "head_virtual_anchor_blocks": pipeline.transformer.head_virtual_anchor_blocks if hasattr(pipeline.transformer, 'head_virtual_anchor_blocks') else None,
                "head_virtual_anchor_gain": pipeline.transformer.head_virtual_anchor_gain if hasattr(pipeline.transformer, 'head_virtual_anchor_gain') else None,
                "head_virtual_anchor_clip_ratio": pipeline.transformer.head_virtual_anchor_clip_ratio if hasattr(pipeline.transformer, 'head_virtual_anchor_clip_ratio') else None,
                "dss_trace_dir": pipeline.transformer.dss_trace_dir if hasattr(pipeline.transformer, 'dss_trace_dir') else None,
                "dss_trace_role": pipeline.transformer.dss_trace_role if hasattr(pipeline.transformer, 'dss_trace_role') else None,
                "dss_trace_steps": sorted(list(pipeline.transformer.dss_trace_steps)) if hasattr(pipeline.transformer, 'dss_trace_steps') and pipeline.transformer.dss_trace_steps is not None else None,
                "dss_student_checkpoint": pipeline.transformer.dss_student_checkpoint if hasattr(pipeline.transformer, 'dss_student_checkpoint') else None,
                "dss_student_cond_checkpoint": pipeline.transformer.dss_student_cond_checkpoint if hasattr(pipeline.transformer, 'dss_student_cond_checkpoint') else None,
                "dss_student_uncond_checkpoint": pipeline.transformer.dss_student_uncond_checkpoint if hasattr(pipeline.transformer, 'dss_student_uncond_checkpoint') else None,
                "dss_student_steps": sorted(list(pipeline.transformer.dss_student_steps)) if hasattr(pipeline.transformer, 'dss_student_steps') and pipeline.transformer.dss_student_steps is not None else None,
                "dss_student_gain": pipeline.transformer.dss_student_gain if hasattr(pipeline.transformer, 'dss_student_gain') else None,
                "dss_student_clip_ratio": pipeline.transformer.dss_student_clip_ratio if hasattr(pipeline.transformer, 'dss_student_clip_ratio') else None,
                "dss_student_steps_taken": pipeline.transformer.dss_student_steps_taken if hasattr(pipeline.transformer, 'dss_student_steps_taken') else None,
                "dss_student_steps_uncond": pipeline.transformer.dss_student_steps_uncond if hasattr(pipeline.transformer, 'dss_student_steps_uncond') else None,
                "dss_student_time": pipeline.transformer.dss_student_time if hasattr(pipeline.transformer, 'dss_student_time') else None,
                "dss_student_time_uncond": pipeline.transformer.dss_student_time_uncond if hasattr(pipeline.transformer, 'dss_student_time_uncond') else None,
                "latent_feedback": config.algo.get("latent_feedback", None) if hasattr(config, 'algo') else None,
                "latent_feedback_gain": pipeline.transformer.latent_feedback_gain if hasattr(pipeline.transformer, 'latent_feedback_gain') else None,
                "latent_feedback_beta": pipeline.transformer.latent_feedback_beta if hasattr(pipeline.transformer, 'latent_feedback_beta') else None,
                "latent_feedback_clip_ratio": pipeline.transformer.latent_feedback_clip_ratio if hasattr(pipeline.transformer, 'latent_feedback_clip_ratio') else None,
                "latent_feedback_low_freq_ratio": pipeline.transformer.latent_feedback_low_freq_ratio if hasattr(pipeline.transformer, 'latent_feedback_low_freq_ratio') else None,
                "latent_feedback_min_gap": pipeline.transformer.latent_feedback_min_gap if hasattr(pipeline.transformer, 'latent_feedback_min_gap') else None,
                "latent_feedback_decay": pipeline.transformer.latent_feedback_decay if hasattr(pipeline.transformer, 'latent_feedback_decay') else None,
                "latent_feedback_trace_mode": pipeline.transformer.latent_feedback_trace_mode if hasattr(pipeline.transformer, 'latent_feedback_trace_mode') else None,
                "latent_feedback_apply_count": latent_feedback_state.get("apply_count"),
                "latent_feedback_calibrate_count": latent_feedback_state.get("calibrate_count"),
                "latent_feedback_trace": pipeline.transformer.latent_feedback_trace if hasattr(pipeline.transformer, 'latent_feedback_trace') else None,
                "velocity_skip": bool(getattr(pipeline.transformer, "velocity_skip_enabled", False)),
                "velocity_skip_actual_steps": sorted(list(pipeline.transformer.velocity_skip_actual_steps)) if hasattr(pipeline.transformer, 'velocity_skip_actual_steps') and pipeline.transformer.velocity_skip_actual_steps is not None else None,
                "velocity_skip_predictor": pipeline.transformer.velocity_skip_predictor if hasattr(pipeline.transformer, 'velocity_skip_predictor') else None,
                "velocity_skip_blend": pipeline.transformer.velocity_skip_blend if hasattr(pipeline.transformer, 'velocity_skip_blend') else None,
                "velocity_skip_history": pipeline.transformer.velocity_skip_history if hasattr(pipeline.transformer, 'velocity_skip_history') else None,
                "velocity_skip_forecast_clip_ratio": pipeline.transformer.velocity_skip_forecast_clip_ratio if hasattr(pipeline.transformer, 'velocity_skip_forecast_clip_ratio') else None,
                "velocity_skip_forecast_low_freq_ratio": pipeline.transformer.velocity_skip_forecast_low_freq_ratio if hasattr(pipeline.transformer, 'velocity_skip_forecast_low_freq_ratio') else None,
                "velocity_skip_curvature_gain": pipeline.transformer.velocity_skip_curvature_gain if hasattr(pipeline.transformer, 'velocity_skip_curvature_gain') else None,
                "velocity_skip_curvature_clip_ratio": pipeline.transformer.velocity_skip_curvature_clip_ratio if hasattr(pipeline.transformer, 'velocity_skip_curvature_clip_ratio') else None,
                "velocity_skip_curvature_decay": pipeline.transformer.velocity_skip_curvature_decay if hasattr(pipeline.transformer, 'velocity_skip_curvature_decay') else None,
                "velocity_skip_clip_ratio": pipeline.transformer.velocity_skip_clip_ratio if hasattr(pipeline.transformer, 'velocity_skip_clip_ratio') else None,
                "velocity_skip_residual_gain": pipeline.transformer.velocity_skip_residual_gain if hasattr(pipeline.transformer, 'velocity_skip_residual_gain') else None,
                "velocity_skip_residual_beta": pipeline.transformer.velocity_skip_residual_beta if hasattr(pipeline.transformer, 'velocity_skip_residual_beta') else None,
                "velocity_skip_decay": pipeline.transformer.velocity_skip_decay if hasattr(pipeline.transformer, 'velocity_skip_decay') else None,
                "velocity_skip_low_freq_ratio": pipeline.transformer.velocity_skip_low_freq_ratio if hasattr(pipeline.transformer, 'velocity_skip_low_freq_ratio') else None,
                "velocity_skip_min_alignment": pipeline.transformer.velocity_skip_min_alignment if hasattr(pipeline.transformer, 'velocity_skip_min_alignment') else None,
                "velocity_skip_detail_feedback": pipeline.transformer.velocity_skip_detail_feedback if hasattr(pipeline.transformer, 'velocity_skip_detail_feedback') else None,
                "velocity_skip_detail_freq_ratio": pipeline.transformer.velocity_skip_detail_freq_ratio if hasattr(pipeline.transformer, 'velocity_skip_detail_freq_ratio') else None,
                "velocity_skip_detail_gain": pipeline.transformer.velocity_skip_detail_gain if hasattr(pipeline.transformer, 'velocity_skip_detail_gain') else None,
                "velocity_skip_detail_clip_ratio": pipeline.transformer.velocity_skip_detail_clip_ratio if hasattr(pipeline.transformer, 'velocity_skip_detail_clip_ratio') else None,
                "velocity_skip_detail_beta": pipeline.transformer.velocity_skip_detail_beta if hasattr(pipeline.transformer, 'velocity_skip_detail_beta') else None,
                "velocity_skip_detail_decay": pipeline.transformer.velocity_skip_detail_decay if hasattr(pipeline.transformer, 'velocity_skip_detail_decay') else None,
                "velocity_skip_detail_min_alignment": pipeline.transformer.velocity_skip_detail_min_alignment if hasattr(pipeline.transformer, 'velocity_skip_detail_min_alignment') else None,
                "velocity_skip_dynamic_anchor_steps": sorted(list(pipeline.transformer.velocity_skip_dynamic_anchor_steps)) if hasattr(pipeline.transformer, 'velocity_skip_dynamic_anchor_steps') and pipeline.transformer.velocity_skip_dynamic_anchor_steps is not None else None,
                "velocity_skip_dynamic_anchor_max_reliability": pipeline.transformer.velocity_skip_dynamic_anchor_max_reliability if hasattr(pipeline.transformer, 'velocity_skip_dynamic_anchor_max_reliability') else None,
                "velocity_skip_dynamic_anchor_min_residual_rel": pipeline.transformer.velocity_skip_dynamic_anchor_min_residual_rel if hasattr(pipeline.transformer, 'velocity_skip_dynamic_anchor_min_residual_rel') else None,
                "velocity_skip_dynamic_anchor_min_gap": pipeline.transformer.velocity_skip_dynamic_anchor_min_gap if hasattr(pipeline.transformer, 'velocity_skip_dynamic_anchor_min_gap') else None,
                "velocity_skip_dynamic_anchor_min_calibrations": pipeline.transformer.velocity_skip_dynamic_anchor_min_calibrations if hasattr(pipeline.transformer, 'velocity_skip_dynamic_anchor_min_calibrations') else None,
                "velocity_skip_trace_mode": pipeline.transformer.velocity_skip_trace_mode if hasattr(pipeline.transformer, 'velocity_skip_trace_mode') else None,
                "velocity_skip_actual_steps_taken": velocity_skip_state.get("actual_steps"),
                "velocity_skip_dynamic_anchor_steps_taken": velocity_skip_state.get("dynamic_anchor_steps"),
                "velocity_skip_skipped_steps": velocity_skip_state.get("skipped_steps"),
                "velocity_skip_apply_count": velocity_skip_state.get("apply_count"),
                "velocity_skip_calibrate_count": velocity_skip_state.get("calibrate_count"),
                "velocity_skip_reliability": velocity_skip_state.get("reliability"),
                "velocity_skip_last_residual_rel_l2": velocity_skip_state.get("last_residual_rel_l2"),
                "velocity_skip_last_stored_residual_rel_l2": velocity_skip_state.get("last_stored_residual_rel_l2"),
                "velocity_skip_last_residual_alignment": velocity_skip_state.get("last_residual_alignment"),
                "velocity_skip_detail_reliability": velocity_skip_state.get("detail_reliability"),
                "velocity_skip_trace": pipeline.transformer.velocity_skip_trace if hasattr(pipeline.transformer, 'velocity_skip_trace') else None,
                "video_self_contrast": config.algo.get("video_self_contrast", None) if hasattr(config, 'algo') else None,
                "video_self_contrast_scale": config.algo.get("video_self_contrast_scale", None) if hasattr(config, 'algo') else None,
                "video_self_contrast_box": config.algo.get("video_self_contrast_box", None) if hasattr(config, 'algo') else None,
                "video_self_contrast_time": video_self_contrast_time,
                "moba_cache": bool(getattr(pipeline.transformer, "moba_cache", False)),
                "moba_cache_on_actual": bool(getattr(pipeline.transformer, "moba_cache_on_actual", False)),
                "seacache_spectrum": bool(getattr(pipeline.transformer, "seacache_spectrum", False)),
                "seacache_threshold": pipeline.transformer.seacache_threshold if hasattr(pipeline.transformer, 'seacache_threshold') else None,
                "seacache_ret_steps": pipeline.transformer.seacache_ret_steps if hasattr(pipeline.transformer, 'seacache_ret_steps') else None,
                "seacache_cutoff_steps": pipeline.transformer.seacache_cutoff_steps if hasattr(pipeline.transformer, 'seacache_cutoff_steps') else None,
                "seacache_exact_steps": sorted(list(pipeline.transformer.seacache_exact_steps)) if hasattr(pipeline.transformer, 'seacache_exact_steps') else None,
                "seacache_channel_stride": pipeline.transformer.seacache_channel_stride if hasattr(pipeline.transformer, 'seacache_channel_stride') else None,
                "seacache_power_exp": pipeline.transformer.seacache_power_exp if hasattr(pipeline.transformer, 'seacache_power_exp') else None,
                "seacache_reuse_mode": pipeline.transformer.seacache_reuse_mode if hasattr(pipeline.transformer, 'seacache_reuse_mode') else None,
                "seacache_tail_start_block": pipeline.transformer.seacache_tail_start_block if hasattr(pipeline.transformer, 'seacache_tail_start_block') else None,
                "seacache_branch_mode": pipeline.transformer.seacache_branch_mode if hasattr(pipeline.transformer, 'seacache_branch_mode') else None,
                "seacache_residual_forecast": pipeline.transformer.seacache_residual_forecast if hasattr(pipeline.transformer, 'seacache_residual_forecast') else None,
                "seacache_residual_forecast_gain": pipeline.transformer.seacache_residual_forecast_gain if hasattr(pipeline.transformer, 'seacache_residual_forecast_gain') else None,
                "seacache_residual_forecast_clip_ratio": pipeline.transformer.seacache_residual_forecast_clip_ratio if hasattr(pipeline.transformer, 'seacache_residual_forecast_clip_ratio') else None,
                "seacache_residual_forecast_max_k": pipeline.transformer.seacache_residual_forecast_max_k if hasattr(pipeline.transformer, 'seacache_residual_forecast_max_k') else None,
                "seacache_cfg_balance": pipeline.transformer.seacache_cfg_balance if hasattr(pipeline.transformer, 'seacache_cfg_balance') else None,
                "seacache_cfg_balance_blend": pipeline.transformer.seacache_cfg_balance_blend if hasattr(pipeline.transformer, 'seacache_cfg_balance_blend') else None,
                "seacache_trace": pipeline.transformer.seacache_trace if hasattr(pipeline.transformer, 'seacache_trace') else None,
                "seacache_trace_uncond": pipeline.transformer.seacache_trace_uncond if hasattr(pipeline.transformer, 'seacache_trace_uncond') else None,
                "seacache_skipped_blocks": pipeline.transformer.seacache_skipped_blocks if hasattr(pipeline.transformer, 'seacache_skipped_blocks') else None,
                "seacache_skipped_blocks_uncond": pipeline.transformer.seacache_skipped_blocks_uncond if hasattr(pipeline.transformer, 'seacache_skipped_blocks_uncond') else None,
                "seacache_updated_steps": pipeline.transformer.seacache_updated_steps if hasattr(pipeline.transformer, 'seacache_updated_steps') else None,
                "seacache_updated_steps_uncond": pipeline.transformer.seacache_updated_steps_uncond if hasattr(pipeline.transformer, 'seacache_updated_steps_uncond') else None,
                "moba_cache_start_block": pipeline.transformer.moba_cache_start_block if hasattr(pipeline.transformer, 'moba_cache_start_block') else None,
                "moba_cache_threshold": pipeline.transformer.moba_cache_threshold if hasattr(pipeline.transformer, 'moba_cache_threshold') else None,
                "moba_cache_adaptive_threshold": pipeline.transformer.moba_cache_adaptive_threshold if hasattr(pipeline.transformer, 'moba_cache_adaptive_threshold') else None,
                "moba_cache_threshold_scale": pipeline.transformer.moba_cache_threshold_scale if hasattr(pipeline.transformer, 'moba_cache_threshold_scale') else None,
                "moba_cache_threshold_beta": pipeline.transformer.moba_cache_threshold_beta if hasattr(pipeline.transformer, 'moba_cache_threshold_beta') else None,
                "moba_cache_threshold_max": pipeline.transformer.moba_cache_threshold_max if hasattr(pipeline.transformer, 'moba_cache_threshold_max') else None,
                "moba_cache_token_stride": pipeline.transformer.moba_cache_token_stride if hasattr(pipeline.transformer, 'moba_cache_token_stride') else None,
                "moba_cache_max_reuse": pipeline.transformer.moba_cache_max_reuse if hasattr(pipeline.transformer, 'moba_cache_max_reuse') else None,
                "moba_cache_warmup_steps": pipeline.transformer.moba_cache_warmup_steps if hasattr(pipeline.transformer, 'moba_cache_warmup_steps') else None,
                "moba_cache_exact_steps": sorted(list(pipeline.transformer.moba_cache_exact_steps)) if hasattr(pipeline.transformer, 'moba_cache_exact_steps') else None,
                "moba_cache_trace": pipeline.transformer.moba_cache_trace if hasattr(pipeline.transformer, 'moba_cache_trace') else None,
                "moba_cache_trace_uncond": pipeline.transformer.moba_cache_trace_uncond if hasattr(pipeline.transformer, 'moba_cache_trace_uncond') else None,
                "moba_cache_skipped_blocks": pipeline.transformer.moba_cache_skipped_blocks if hasattr(pipeline.transformer, 'moba_cache_skipped_blocks') else None,
                "moba_cache_skipped_blocks_uncond": pipeline.transformer.moba_cache_skipped_blocks_uncond if hasattr(pipeline.transformer, 'moba_cache_skipped_blocks_uncond') else None,
                "moba_cache_updated_steps": pipeline.transformer.moba_cache_updated_steps if hasattr(pipeline.transformer, 'moba_cache_updated_steps') else None,
                "moba_cache_updated_steps_uncond": pipeline.transformer.moba_cache_updated_steps_uncond if hasattr(pipeline.transformer, 'moba_cache_updated_steps_uncond') else None,
                "moba_cache_num_blocks": moba_cache_num_blocks,
                "moba_cache_exact_block_count": moba_cache_exact_block_count,
                "moba_cache_executed_block_count": moba_cache_executed_block_count,
                "moba_cache_block_compute_ratio": moba_cache_block_compute_ratio,
            }
            with open(json_path, "w") as f:
                json.dump(stats, f, indent=4)
            print(cur_output_path)
            print(stats)


@hydra.main(version_base=None, config_path="../configs", config_name="base")
def main(config):
    mp.set_start_method("spawn", force=True)
    processes = []
    num_processes = config.ngpu
    prompt_file = config.prompt_file
    total_prompt_num = config.total_prompt_num
    with open(prompt_file, 'r') as f:
        all_prompts = f.read().splitlines()
        start = int(config.get("prompt_start", 0))
        prompts = all_prompts[start:start+total_prompt_num]
        prompt_items = list(enumerate(prompts, start=start))
    # split prompts into num_processes parts
    prompts_splitted = [prompt_items[i::num_processes] for i in range(num_processes)]

    output_base_path = config.output_base_path
    exp_name = config.exp_name
    output_path = os.path.join(output_base_path, exp_name)
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    
    for rank in range(num_processes):
        p = mp.Process(
            target=worker,
            args=(
                rank,
                prompts_splitted[rank],
                output_path,
                config,
            ),
        )
        p.start()
        processes.append(p)
    for p in processes:
        p.join()


if __name__ == "__main__":
    main()
