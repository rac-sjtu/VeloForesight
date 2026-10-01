import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch

from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from cache_functions.cache_init import cache_init
from utils import (
    step_derivative_approximation,
    step_taylor_formula,
)


def _missing_optional_utils_helper(name: str):
    def _missing(*args, **kwargs):
        raise RuntimeError(
            f"Optional Wan feature helper '{name}' is unavailable in the "
            "current Spectrum utils implementation. This helper is only "
            "required by partial/virtual/guidance feature-anchor branches "
            "and is not required by direct-velocity SCCV."
        )
    return _missing


try:
    from utils import step_virtual_anchor_update
except ImportError:
    step_virtual_anchor_update = _missing_optional_utils_helper(
        "step_virtual_anchor_update"
    )

try:
    from utils import step_derivative_approximation_for_key
except ImportError:
    step_derivative_approximation_for_key = _missing_optional_utils_helper(
        "step_derivative_approximation_for_key"
    )

try:
    from utils import step_taylor_formula_for_key
except ImportError:
    step_taylor_formula_for_key = _missing_optional_utils_helper(
        "step_taylor_formula_for_key"
    )


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _dss_apply_student(self, output: torch.Tensor, current: Dict, actual_forward: bool, is_uncond: bool) -> torch.Tensor:
    branch = "uncond" if is_uncond else "cond"
    branch_student_name = "dss_student_uncond" if is_uncond else "dss_student_cond"
    student = getattr(self, branch_student_name, None)
    student_kind = "branch"
    if student is None:
        student = getattr(self, "dss_student", None)
        student_kind = "shared"
    steps = getattr(self, "dss_student_steps", None)
    step = int(current["step"])
    if student is None or steps is None or step not in steps or actual_forward:
        return output
    t0 = time.perf_counter()
    with torch.no_grad():
        param = next(student.parameters())
        x = output.to(dtype=param.dtype)
        residual = student(x, step=step).to(torch.float32)
        gain = float(getattr(self, "dss_student_gain", 1.0))
        scaled = gain * residual
        clip_ratio = float(getattr(self, "dss_student_clip_ratio", 0.05) or 0.0)
        base = output.to(torch.float32)
        if clip_ratio > 0.0:
            denom = base.norm().clamp_min(1e-6)
            rel = scaled.norm() / denom
            if rel > clip_ratio:
                scaled = scaled * (clip_ratio / rel)
        corrected = (base + scaled).to(output.dtype)
    if output.is_cuda:
        torch.cuda.synchronize(output.device)
    elapsed = time.perf_counter() - t0
    total_name = "dss_student_time_uncond" if is_uncond else "dss_student_time"
    setattr(self, total_name, float(getattr(self, total_name, 0.0)) + elapsed)
    trace_name = "dss_student_steps_uncond" if is_uncond else "dss_student_steps_taken"
    trace = getattr(self, trace_name, None)
    if trace is None:
        trace = []
        setattr(self, trace_name, trace)
    trace.append({"step": step, "branch": branch, "student": student_kind, "time": elapsed})
    return corrected


def _dss_save_trace(self, output: torch.Tensor, current: Dict, actual_forward: bool, is_uncond: bool) -> None:
    trace_dir = getattr(self, "dss_trace_dir", None)
    trace_steps = getattr(self, "dss_trace_steps", None)
    if trace_dir is None or trace_steps is None:
        return
    step = int(current["step"])
    if step not in trace_steps:
        return
    role = str(getattr(self, "dss_trace_role", "trace"))
    branch = "uncond" if is_uncond else "cond"
    ctx = getattr(self, "dss_trace_context", None) or {}
    name = str(ctx.get("name", f"sample_step{step}"))
    safe_name = name.replace("/", "_")
    out_dir = Path(trace_dir) / role / branch
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample": output.detach().to(device="cpu", dtype=torch.float16),
        "step": step,
        "actual_forward": bool(actual_forward),
        "branch": branch,
        "role": role,
        "name": name,
        "prompt": ctx.get("prompt"),
        "prompt_index": ctx.get("prompt_index"),
        "repeat_index": ctx.get("repeat_index"),
        "seed": ctx.get("seed"),
    }
    torch.save(payload, out_dir / f"step{step:02d}_{safe_name}.pt")


def _moba_proxy(hidden_states: torch.Tensor, token_stride: int) -> torch.Tensor:
    """Compact token-change proxy for training-free tail-block reuse."""
    stride = max(1, int(token_stride))
    x = hidden_states.detach()
    if x.ndim >= 3 and stride > 1:
        x = x[:, ::stride, :]
    x = x.to(torch.float32)
    if x.ndim >= 3:
        x = x.mean(dim=-1)
    return x.reshape(-1)


def _moba_run_blocks(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep_proj: torch.Tensor,
    rotary_emb: torch.Tensor,
    temp_dict: Dict,
    current: Dict,
    is_uncond: bool,
) -> torch.Tensor:
    """Run exact prefix blocks and adaptively reuse the cached tail transform."""
    step = int(current["step"])
    num_blocks = len(self.blocks)
    start_block = int(getattr(self, "moba_cache_start_block", max(1, num_blocks // 2)) or 0)
    start_block = max(0, min(start_block, num_blocks))
    cache = temp_dict.setdefault("moba_tail_cache", {})
    cache_key = "uncond_tail" if is_uncond else "cond_tail"
    entry = cache.get(cache_key)
    base_threshold = float(getattr(self, "moba_cache_threshold", 0.08))
    adaptive_threshold = bool(getattr(self, "moba_cache_adaptive_threshold", False))
    threshold_scale = float(getattr(self, "moba_cache_threshold_scale", 1.0))
    threshold_beta = float(getattr(self, "moba_cache_threshold_beta", 0.8))
    threshold_max = float(getattr(self, "moba_cache_threshold_max", base_threshold))
    threshold_max = max(base_threshold, threshold_max)
    token_stride = int(getattr(self, "moba_cache_token_stride", 8) or 1)
    max_reuse = int(getattr(self, "moba_cache_max_reuse", 4) or 0)
    warmup = int(getattr(self, "moba_cache_warmup_steps", 5) or 0)
    exact_steps = getattr(self, "moba_cache_exact_steps", None) or set()
    exact_steps = {int(x) for x in exact_steps}
    branch = "uncond" if is_uncond else "cond"

    for index_block in range(start_block):
        hidden_states = self.blocks[index_block](
            hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
        )
    pre_tail = hidden_states
    proxy = _moba_proxy(pre_tail, token_stride)
    ema_key = f"{cache_key}_rel_ema"
    rel_ema_before = cache.get(ema_key)
    threshold = base_threshold
    if adaptive_threshold and rel_ema_before is not None:
        threshold = min(threshold_max, max(base_threshold, float(rel_ema_before) * threshold_scale))

    can_reuse = (
        entry is not None
        and step >= warmup
        and step not in exact_steps
        and start_block < num_blocks
        and int(entry.get("reuse_count", 0)) < max_reuse
    )
    rel = None
    reused = False
    skipped_blocks = 0
    if entry is not None and start_block < num_blocks:
        prev_proxy = entry["proxy"].to(proxy.device)
        denom = prev_proxy.norm(p=2).clamp_min(1e-6)
        rel = float(((proxy - prev_proxy).norm(p=2) / denom).detach().cpu())
        if adaptive_threshold:
            previous = cache.get(ema_key)
            cache[ema_key] = rel if previous is None else threshold_beta * float(previous) + (1.0 - threshold_beta) * rel
    if can_reuse and rel is not None:
        if rel <= threshold:
            residual = entry["residual"].to(device=pre_tail.device, dtype=pre_tail.dtype)
            hidden_states = pre_tail + residual
            entry["reuse_count"] = int(entry.get("reuse_count", 0)) + 1
            reused = True
            skipped_blocks = num_blocks - start_block

    if not reused:
        for index_block in range(start_block, num_blocks):
            hidden_states = self.blocks[index_block](
                hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
            )
        if start_block < num_blocks:
            cache[cache_key] = {
                "proxy": proxy.detach().to(torch.float32),
                "residual": (hidden_states.detach() - pre_tail.detach()).to(pre_tail.dtype),
                "reuse_count": 0,
            }
            if adaptive_threshold and rel is not None:
                cache[ema_key] = cache.get(ema_key, rel)

    trace_name = "moba_cache_trace_uncond" if is_uncond else "moba_cache_trace"
    trace = getattr(self, trace_name, None)
    if trace is None:
        trace = []
        setattr(self, trace_name, trace)
    trace.append({
        "step": step,
        "branch": branch,
        "reused_tail": bool(reused),
        "num_blocks": int(num_blocks),
        "start_block": int(start_block),
        "skipped_blocks": int(skipped_blocks),
        "rel_proxy_change": rel,
        "threshold": threshold,
        "base_threshold": base_threshold,
        "adaptive_threshold": bool(adaptive_threshold),
        "rel_ema_before": float(rel_ema_before) if rel_ema_before is not None else None,
        "rel_ema_after": float(cache.get(ema_key)) if cache.get(ema_key) is not None else None,
        "cache_reuse_count": int(cache.get(cache_key, {}).get("reuse_count", 0)) if cache.get(cache_key) is not None else 0,
    })
    skip_attr = "moba_cache_skipped_blocks_uncond" if is_uncond else "moba_cache_skipped_blocks"
    update_attr = "moba_cache_updated_steps_uncond" if is_uncond else "moba_cache_updated_steps"
    setattr(self, skip_attr, int(getattr(self, skip_attr, 0)) + int(skipped_blocks))
    if not reused:
        updates = getattr(self, update_attr, None)
        if updates is None:
            updates = []
            setattr(self, update_attr, updates)
        updates.append(step)
    return hidden_states


def _seacache_ab_from_scheduler(self, step: int) -> Tuple[float, float]:
    scheduler = getattr(self, "seacache_scheduler", None)
    sigma = None
    if scheduler is not None and hasattr(scheduler, "sigmas"):
        sigmas = scheduler.sigmas
        if isinstance(sigmas, torch.Tensor) and sigmas.numel() > 0:
            idx = max(0, min(int(step), int(sigmas.numel()) - 1))
            sigma = float(sigmas[idx].detach().cpu())
    if sigma is None:
        num_steps = max(1, int(getattr(self, "num_steps", step + 1)))
        sigma = 1.0 - (float(step) + 1.0) / float(num_steps)
    sigma = max(1e-6, min(1.0 - 1e-6, sigma))
    return 1.0 - sigma, sigma


def _seacache_apply_sea_filter(
    x: torch.Tensor,
    a: float,
    b: float,
    power_exp: float,
    eps: float = 1e-16,
) -> torch.Tensor:
    """Official SeaCache-style separable SEA filter on the F/H/W axes."""
    x32 = x.contiguous().to(torch.float32)
    dims = (1, 2, 3)
    X = torch.fft.fftn(x32, dim=dims)
    H = None
    for ax in dims:
        n = x32.shape[ax]
        freq = torch.fft.fftfreq(n, device=x32.device, dtype=torch.float32)
        rad = torch.abs(freq)
        sx0 = 1.0 / ((rad ** float(power_exp)) + eps)
        h1 = (float(a) * sx0) / ((float(a) * float(a) * sx0) + (float(b) * float(b)) + eps)
        shape = [1] * x32.ndim
        shape[ax] = h1.shape[0]
        h1 = h1.reshape(shape)
        H = h1 if H is None else H * h1
    meanv = torch.mean(H)
    if torch.isfinite(meanv) and meanv > 0:
        H = H / meanv
    return torch.fft.ifftn(X * H, dim=dims).real


def _seacache_proxy(
    self,
    hidden_states: torch.Tensor,
    timestep_proj: torch.Tensor,
    post_patch_shape: Tuple[int, int, int],
    step: int,
) -> torch.Tensor:
    shift_msa, scale_msa, _, _, _, _ = (
        self.blocks[0].scale_shift_table.to(timestep_proj.device) + timestep_proj.float()
    ).chunk(6, dim=1)
    modulated = self.blocks[0].norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa
    batch = modulated.shape[0]
    frames, height, width = post_patch_shape
    modulated = modulated.reshape(batch, frames, height, width, modulated.shape[-1])
    channel_stride = max(1, int(getattr(self, "seacache_channel_stride", 64) or 1))
    if channel_stride > 1:
        modulated = modulated[..., ::channel_stride]
    a, b = _seacache_ab_from_scheduler(self, step)
    power_exp = float(getattr(self, "seacache_power_exp", 3.0))
    filtered = _seacache_apply_sea_filter(modulated, a, b, power_exp)
    return filtered.detach().to(torch.float32)


def _seacache_rel_l1(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-16) -> float:
    num = (a - b).abs().mean()
    den = b.abs().mean() + eps
    return float((num / den).detach().cpu())


def _seacache_update_residual_history(state: Dict, key: str, step: int, residual: torch.Tensor) -> None:
    history_key = f"{key}_history"
    history = state.setdefault(history_key, [])
    history.append((int(step), residual.detach().to(residual.dtype)))
    if len(history) > 2:
        del history[:-2]


def _seacache_forecast_residual(
    self,
    state: Dict,
    key: str,
    step: int,
    fallback: torch.Tensor,
) -> Tuple[torch.Tensor, bool, Optional[float], Optional[float]]:
    if not bool(getattr(self, "seacache_residual_forecast", False)):
        return fallback, False, None, None
    history = state.get(f"{key}_history") or []
    if len(history) < 2:
        return fallback, False, None, None
    s0, r0 = history[-2]
    s1, r1 = history[-1]
    denom = max(int(s1) - int(s0), 1)
    k = max(0.0, float(int(step) - int(s1)) / float(denom))
    max_k = float(getattr(self, "seacache_residual_forecast_max_k", 1.0))
    k = min(k, max(0.0, max_k))
    gain = float(getattr(self, "seacache_residual_forecast_gain", 0.5))
    if gain <= 0.0 or k <= 0.0:
        return fallback, False, 0.0, k
    base = fallback.to(torch.float32)
    delta = (r1.to(device=fallback.device, dtype=torch.float32) - r0.to(device=fallback.device, dtype=torch.float32)) * (gain * k)
    clip_ratio = float(getattr(self, "seacache_residual_forecast_clip_ratio", 0.04) or 0.0)
    rel_t = delta.norm(p=2) / base.norm(p=2).clamp_min(1e-6)
    if clip_ratio > 0.0:
        scale = torch.clamp(
            torch.as_tensor(clip_ratio, device=delta.device, dtype=delta.dtype) / rel_t.clamp_min(1e-8),
            max=1.0,
        )
        delta = delta * scale
    forecast = (base + delta).to(dtype=fallback.dtype)
    return forecast, True, float(rel_t.detach().cpu()), k


def _seacache_store_cfg_residual(self, residual: torch.Tensor, is_uncond: bool) -> None:
    attr = "seacache_last_residual_uncond" if is_uncond else "seacache_last_residual_cond"
    setattr(self, attr, residual.detach().to(residual.dtype))


def _seacache_cfg_balance_residual(
    self,
    residual: torch.Tensor,
    is_uncond: bool,
) -> Tuple[torch.Tensor, bool]:
    if not bool(getattr(self, "seacache_cfg_balance", False)):
        return residual, False
    cond = getattr(self, "seacache_last_residual_cond", None)
    uncond = getattr(self, "seacache_last_residual_uncond", None)
    if cond is None or uncond is None:
        return residual, False
    blend = float(getattr(self, "seacache_cfg_balance_blend", 0.5))
    blend = max(0.0, min(1.0, blend))
    if blend <= 0.0:
        return residual, False
    cond = cond.to(device=residual.device, dtype=torch.float32)
    uncond = uncond.to(device=residual.device, dtype=torch.float32)
    common = 0.5 * (cond + uncond)
    balanced = (1.0 - blend) * residual.to(torch.float32) + blend * common
    return balanced.to(dtype=residual.dtype), True


def _seacache_run_blocks(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep_proj: torch.Tensor,
    rotary_emb: torch.Tensor,
    temp_dict: Dict,
    current: Dict,
    is_uncond: bool,
    post_patch_shape: Tuple[int, int, int],
) -> torch.Tensor:
    """SeaCache-style residual reuse on actual Spectrum refreshes."""
    step = int(current["step"])
    branch = "uncond" if is_uncond else "cond"
    block_count = len(self.blocks)
    reuse_mode = str(getattr(self, "seacache_reuse_mode", "full") or "full").lower()
    if reuse_mode not in {"full", "tail"}:
        reuse_mode = "full"
    tail_start_block = int(getattr(self, "seacache_tail_start_block", block_count // 2) or 0)
    if reuse_mode == "tail":
        tail_start_block = max(0, min(tail_start_block, max(0, block_count - 1)))
    else:
        tail_start_block = 0
    residual_key = "previous_tail_residual" if reuse_mode == "tail" else "previous_residual"
    cache = temp_dict.setdefault("seacache_cache", {})
    state = cache.setdefault("state", {
        "previous_proxy": None,
        "previous_residual": None,
        "previous_tail_residual": None,
        "accumulated": 0.0,
    })
    threshold = float(getattr(self, "seacache_threshold", 0.2))
    ret_steps = int(getattr(self, "seacache_ret_steps", 5))
    cutoff_steps = int(getattr(self, "seacache_cutoff_steps", int(getattr(self, "num_steps", 50))))
    exact_steps = getattr(self, "seacache_exact_steps", None) or set()
    exact_steps = {int(x) for x in exact_steps}
    branch_mode = str(getattr(self, "seacache_branch_mode", "both") or "both").lower()
    if branch_mode not in {"both", "cond", "uncond"}:
        branch_mode = "both"

    proxy = _seacache_proxy(self, hidden_states, timestep_proj, post_patch_shape, step)
    prev_proxy = state.get("previous_proxy")
    rel = None
    accumulated_before = float(state.get("accumulated", 0.0))
    force_exact_reason = None
    if prev_proxy is None or state.get(residual_key) is None:
        force_exact_reason = "init"
    elif step < ret_steps:
        force_exact_reason = "retention"
    elif step >= cutoff_steps:
        force_exact_reason = "cutoff"
    elif step in exact_steps:
        force_exact_reason = "exact_step"
    elif branch_mode == "cond" and is_uncond:
        force_exact_reason = "branch_mode"
    elif branch_mode == "uncond" and not is_uncond:
        force_exact_reason = "branch_mode"

    should_calc = True
    accumulated_after = accumulated_before
    if prev_proxy is not None and state.get(residual_key) is not None:
        rel = _seacache_rel_l1(proxy, prev_proxy.to(proxy.device))
        accumulated_after = accumulated_before + rel
        if force_exact_reason is None and accumulated_after < threshold:
            should_calc = False
        elif force_exact_reason is None:
            force_exact_reason = "threshold"

    skipped_blocks = 0
    ori_hidden_states = hidden_states
    forecast_used = False
    forecast_rel = None
    forecast_k = None
    cfg_balanced = False
    if should_calc:
        pre_tail_hidden_states = None
        for block_index, block in enumerate(self.blocks):
            if reuse_mode == "tail" and block_index == tail_start_block:
                pre_tail_hidden_states = hidden_states
            hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)
        residual = (hidden_states.detach() - ori_hidden_states.detach()).to(ori_hidden_states.dtype)
        state["previous_residual"] = residual
        _seacache_update_residual_history(state, "previous_residual", step, residual)
        if reuse_mode == "full":
            _seacache_store_cfg_residual(self, residual, is_uncond)
        if reuse_mode == "tail" and pre_tail_hidden_states is not None:
            tail_residual = (
                hidden_states.detach() - pre_tail_hidden_states.detach()
            ).to(pre_tail_hidden_states.dtype)
            state["previous_tail_residual"] = tail_residual
            _seacache_update_residual_history(state, "previous_tail_residual", step, tail_residual)
            _seacache_store_cfg_residual(self, tail_residual, is_uncond)
        state["accumulated"] = 0.0
        update_attr = "seacache_updated_steps_uncond" if is_uncond else "seacache_updated_steps"
        updates = getattr(self, update_attr, None)
        if updates is None:
            updates = []
            setattr(self, update_attr, updates)
        updates.append(step)
    else:
        if reuse_mode == "tail":
            hidden_states = ori_hidden_states
            for block_index in range(tail_start_block):
                hidden_states = self.blocks[block_index](
                    hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                )
            residual = state["previous_tail_residual"].to(
                device=hidden_states.device, dtype=hidden_states.dtype
            )
            residual, cfg_balanced = _seacache_cfg_balance_residual(self, residual, is_uncond)
            residual, forecast_used, forecast_rel, forecast_k = _seacache_forecast_residual(
                self, state, "previous_tail_residual", step, residual
            )
            hidden_states = hidden_states + residual
            skipped_blocks = block_count - tail_start_block
        else:
            residual = state["previous_residual"].to(
                device=ori_hidden_states.device, dtype=ori_hidden_states.dtype
            )
            residual, cfg_balanced = _seacache_cfg_balance_residual(self, residual, is_uncond)
            residual, forecast_used, forecast_rel, forecast_k = _seacache_forecast_residual(
                self, state, "previous_residual", step, residual
            )
            hidden_states = ori_hidden_states + residual
            skipped_blocks = block_count
        state["accumulated"] = accumulated_after

    state["previous_proxy"] = proxy.clone()
    trace_name = "seacache_trace_uncond" if is_uncond else "seacache_trace"
    trace = getattr(self, trace_name, None)
    if trace is None:
        trace = []
        setattr(self, trace_name, trace)
    trace.append({
        "step": step,
        "branch": branch,
        "reused_blocks": not should_calc,
        "skipped_blocks": int(skipped_blocks),
        "rel_l1": rel,
        "accumulated_before": accumulated_before,
        "accumulated_after": float(state.get("accumulated", 0.0)),
        "threshold": threshold,
        "force_exact_reason": force_exact_reason,
        "ret_steps": ret_steps,
        "cutoff_steps": cutoff_steps,
        "reuse_mode": reuse_mode,
        "branch_mode": branch_mode,
        "tail_start_block": int(tail_start_block),
        "channel_stride": int(getattr(self, "seacache_channel_stride", 64) or 1),
        "power_exp": float(getattr(self, "seacache_power_exp", 3.0)),
        "residual_forecast": bool(getattr(self, "seacache_residual_forecast", False)),
        "forecast_used": bool(forecast_used),
        "forecast_rel_l2": forecast_rel,
        "forecast_k": forecast_k,
        "cfg_balance": bool(getattr(self, "seacache_cfg_balance", False)),
        "cfg_balanced": bool(cfg_balanced),
        "cfg_balance_blend": float(getattr(self, "seacache_cfg_balance_blend", 0.0) or 0.0),
    })
    skip_attr = "seacache_skipped_blocks_uncond" if is_uncond else "seacache_skipped_blocks"
    setattr(self, skip_attr, int(getattr(self, skip_attr, 0)) + int(skipped_blocks))
    return hidden_states


def _sea_low_frequency_proxy(hidden_states: torch.Tensor, ratio: float) -> torch.Tensor:
    """Return a cheap low-frequency latent proxy for refresh scheduling."""
    ratio = max(0.01, min(float(ratio), 1.0))
    x = hidden_states.detach().to(torch.float32)
    if x.ndim == 5:
        x = x.mean(dim=1)  # [B, F, H, W]
        freq = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
        h_cut = max(1, int(math.ceil(freq.shape[-2] * ratio)))
        w_cut = max(1, int(math.ceil(freq.shape[-1] * ratio)))
        low = freq[..., :h_cut, :w_cut].contiguous()
        return torch.view_as_real(low).reshape(-1)
    return x.reshape(-1)


def _sea_score(self, proxy: torch.Tensor, is_uncond: bool) -> Tuple[float, float, bool]:
    prev_name = "sea_prev_proxy_uncond" if is_uncond else "sea_prev_proxy"
    ema_name = "sea_score_ema_uncond" if is_uncond else "sea_score_ema"
    prev = getattr(self, prev_name, None)
    beta = float(getattr(self, "sea_beta", 0.8))

    if prev is None:
        score = 0.0
        baseline = 0.0
        have_prev = False
    else:
        prev = prev.to(proxy.device)
        diff = proxy - prev
        denom = prev.norm(p=2).clamp_min(1e-6)
        score = float((diff.norm(p=2) / denom).detach().cpu())
        old_ema = getattr(self, ema_name, None)
        baseline = score if old_ema is None else float(old_ema)
        have_prev = True

    old_ema = getattr(self, ema_name, None)
    new_ema = score if old_ema is None else beta * float(old_ema) + (1.0 - beta) * score
    setattr(self, ema_name, new_ema)
    setattr(self, prev_name, proxy.detach().clone())
    return score, baseline, have_prev


def _sea_actual_forward(
    self,
    proxy: torch.Tensor,
    current: Dict,
    cur_cnt: int,
    cur_num_consecutive_cached_steps: int,
    cur_actual_forward_counter: int,
    is_uncond: bool,
) -> Tuple[bool, str]:
    score, baseline, have_prev = _sea_score(self, proxy, is_uncond)
    trace_name = "sea_score_trace_uncond" if is_uncond else "sea_score_trace"
    trace = getattr(self, trace_name, None)
    if trace is None:
        trace = []
        setattr(self, trace_name, trace)
    trace.append({
        "step": int(current["step"]),
        "score": score,
        "baseline": baseline,
    })

    if cur_cnt < self.warmup_steps:
        return True, "warmup"

    target = int(getattr(self, "sea_target_forwards", self.num_steps))
    target = max(1, min(target, int(self.num_steps)))
    step = int(current["step"])
    terminal_steps = getattr(self, "sea_terminal_steps", None) or set()
    terminal_steps = {int(x) for x in terminal_steps}
    slots_left = target - int(cur_actual_forward_counter)
    steps_left = int(self.num_steps) - int(cur_cnt)
    if slots_left <= 0:
        return False, "budget_exhausted"
    if step in terminal_steps:
        return True, "terminal_reserved"

    future_terminal_count = sum(1 for x in terminal_steps if x > step)
    decision_slots_left = slots_left - future_terminal_count
    decision_steps_left = max(0, steps_left - future_terminal_count)
    if decision_slots_left <= 0:
        return False, "terminal_reserve"
    if decision_slots_left >= decision_steps_left:
        return True, "budget_catchup"

    terminal_post_count = sum(1 for x in terminal_steps if x >= int(self.warmup_steps))
    post_warmup_target = max(0, target - int(self.warmup_steps) - terminal_post_count)
    if post_warmup_target > 0:
        post_warmup_steps = max(1, int(self.num_steps) - int(self.warmup_steps))
        elapsed_post_warmup = max(1, int(cur_cnt) - int(self.warmup_steps) + 1)
        allowed_nonterminal = int(math.ceil(post_warmup_target * elapsed_post_warmup / post_warmup_steps))
        actual_nonterminal = max(0, int(cur_actual_forward_counter) - int(self.warmup_steps))
        if actual_nonterminal >= allowed_nonterminal:
            return False, "budget_spread"

    min_gap = max(0, int(getattr(self, "sea_min_gap", 2)))
    max_gap = max(min_gap + 1, int(getattr(self, "sea_max_gap", 12)))
    cached_gap = int(cur_num_consecutive_cached_steps) + 1
    if cached_gap < min_gap:
        return False, "min_gap"

    threshold = float(getattr(self, "sea_threshold", 1.10))
    if have_prev and baseline > 0.0 and score >= threshold * baseline:
        return True, "sea_trigger"
    if cached_gap >= max_gap:
        return True, "max_gap"

    budget_gap = max(min_gap + 1, int(math.ceil(decision_steps_left / max(decision_slots_left, 1))))
    if cached_gap >= budget_gap:
        return True, "budget_gap"

    return False, "skip"


def our_wan_forward(
    self,
    hidden_states: torch.Tensor,
    timestep: torch.LongTensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_image: Optional[torch.Tensor] = None,
    return_dict: bool = True,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    temp_dict = {},
    is_uncond: bool = False,
    step_index: Optional[int] = None,
    scheduler_coord: Optional[float] = None,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    ####### Here ######
    if temp_dict is None:
        temp_dict = {}
    if temp_dict.get("cache_dic", None) is None:
        temp_dict["cache_dic"], temp_dict["current"] = cache_init(self)

    if attention_kwargs is not None:
        attention_kwargs = attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0

    if USE_PEFT_BACKEND:
        # weight the lora layers by setting `lora_scale` for each PEFT layer
        scale_lora_layers(self, lora_scale)
    else:
        if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
            logger.warning(
                "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
            )

    batch_size, num_channels, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = self.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    sea_proxy = None
    if getattr(self, "sea_spectrum", False):
        sea_proxy = _sea_low_frequency_proxy(hidden_states, getattr(self, "sea_low_freq_ratio", 0.25))

    rotary_emb = self.rope(hidden_states)

    hidden_states = self.patch_embedding(hidden_states)
    hidden_states = hidden_states.flatten(2).transpose(1, 2)

    temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
        timestep, encoder_hidden_states, encoder_hidden_states_image
    )
    timestep_proj = timestep_proj.unflatten(1, (6, -1))

    if encoder_hidden_states_image is not None:
        encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

    ########## Here ##########
    cache_dic = temp_dict["cache_dic"]
    current = temp_dict["current"]

    # The pipeline may skip the transformer entirely on non-anchor steps.
    # Therefore the cache-local counter is not a reliable denoising timestep.
    # Use the real scheduler-loop index supplied by our_wan_call.
    if step_index is not None:
        current["step"] = int(step_index)
    if scheduler_coord is not None:
        current["scheduler_coord"] = float(scheduler_coord)
    executed_step = int(current["step"])

    if not is_uncond:
        cur_cnt = self.cnt
        cur_num_consecutive_cached_steps = self.num_consecutive_cached_steps
        cur_curr_ws = getattr(self, "curr_ws", None)
        cur_actual_forward_counter = self.actual_forward_counter
    else:
        cur_cnt = self.cnt_uncond
        cur_num_consecutive_cached_steps = self.num_consecutive_cached_steps_uncond
        cur_curr_ws = getattr(self, "curr_ws_uncond", None)
        cur_actual_forward_counter = self.actual_forward_counter_uncond
    
    actual_forward = True
    activation_reason = "nocache"
    manual_steps = getattr(self, "manual_actual_steps", None)
    if is_uncond and getattr(self, "manual_actual_steps_uncond", None) is not None:
        manual_steps = getattr(self, "manual_actual_steps_uncond", None)
    velocity_skip_enabled = bool(getattr(self, "velocity_skip_enabled", False))
    if velocity_skip_enabled:
        # In direct-velocity mode the pipeline calls the transformer only on
        # anchors. Every such call must therefore execute the complete DiT.
        actual_forward = True
        activation_reason = "velocity_anchor_full"
    elif getattr(self, "moba_cache", False):
        actual_forward = True
        activation_reason = "moba_full_step"
    elif manual_steps is not None:
        actual_forward = int(current["step"]) in manual_steps
        activation_reason = "manual_schedule" if actual_forward else "manual_skip"
        if actual_forward and cur_cnt >= self.warmup_steps:
            current["block_activated_steps"].append(current["step"])
    elif getattr(self, "sea_spectrum", False):
        actual_forward, activation_reason = _sea_actual_forward(
            self,
            sea_proxy,
            current,
            cur_cnt,
            cur_num_consecutive_cached_steps,
            cur_actual_forward_counter,
            is_uncond,
        )
        if cur_cnt >= self.warmup_steps and cur_curr_ws is not None:
            sea_target = int(getattr(self, "sea_target_forwards", self.num_steps))
            alpha_due = (cur_num_consecutive_cached_steps + 1) % math.floor(cur_curr_ws) == 0
            if (
                alpha_due
                and activation_reason != "terminal_reserve"
                and cur_actual_forward_counter < min(sea_target, int(self.num_steps))
            ):
                actual_forward = True
                activation_reason = "alpha_floor"
        if actual_forward and cur_cnt >= self.warmup_steps:
            if cur_curr_ws is not None:
                cur_curr_ws += self.flex_window
                cur_curr_ws = round(cur_curr_ws, 3)
            current["block_activated_steps"].append(current["step"])
    elif cur_cnt >= self.warmup_steps:
        # can_use_cache = ((self.cnt + 1 - self.warmup_steps) % self.window_size != 0)
        actual_forward = (cur_num_consecutive_cached_steps + 1) % math.floor(cur_curr_ws) == 0
        if actual_forward:
            cur_curr_ws += self.flex_window
            cur_curr_ws = round(cur_curr_ws, 3)
            current["block_activated_steps"].append(current["step"])

    cur_cnt += 1
    if actual_forward:
        cur_num_consecutive_cached_steps = 0
    else:
        cur_num_consecutive_cached_steps += 1
    
    if cur_cnt == self.num_steps:
        # Reset counters
        cur_cnt = 0
        cur_num_consecutive_cached_steps = 0
        cur_curr_ws = self.window_size if hasattr(self, 'window_size') and self.window_size is not None else None
    
    if actual_forward:
        cur_actual_forward_counter += 1
        if manual_steps is not None:
            steps_name = "tail_actual_steps_uncond" if is_uncond else "tail_actual_steps"
            steps = getattr(self, steps_name, None)
            if steps is None:
                steps = []
                setattr(self, steps_name, steps)
            steps.append(int(current["step"]))
        if getattr(self, "sea_spectrum", False):
            steps_name = "sea_actual_steps_uncond" if is_uncond else "sea_actual_steps"
            steps = getattr(self, steps_name, None)
            if steps is None:
                steps = []
                setattr(self, steps_name, steps)
            steps.append(int(current["step"]))
    
    if not actual_forward:
        partial_steps = getattr(self, "partial_anchor_steps", None)
        partial_tail_blocks = int(getattr(self, "partial_anchor_tail_blocks", 0) or 0)
        partial_blend_gain = getattr(self, "partial_anchor_blend_gain", None)
        head_steps = getattr(self, "head_virtual_anchor_steps", None)
        head_blocks = int(getattr(self, "head_virtual_anchor_blocks", 0) or 0)
        did_partial_anchor = False
        if (
            head_steps is not None
            and int(current["step"]) in head_steps
            and head_blocks > 0
            and "head_to_final_residual_forecaster" in cache_dic["cache"]
        ):
            try:
                base_out = step_taylor_formula(cache_dic=cache_dic, current=current)
                head_hidden_states = hidden_states
                stop_block = min(head_blocks, len(self.blocks))
                for index_block in range(stop_block):
                    head_hidden_states = self.blocks[index_block](
                        head_hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                    )
                head_feat = head_hidden_states.reshape(-1, head_hidden_states.shape[-1]).unsqueeze(0)
                residual = step_taylor_formula_for_key(
                    cache_dic=cache_dic, current=current, cache_key="head_to_final_residual_forecaster"
                ).to(head_feat.dtype)
                anchor_out = head_feat + residual
                gain_value = getattr(self, "head_virtual_anchor_gain", None)
                gain = 1.0 if gain_value is None else float(gain_value)
                delta = anchor_out.float() - base_out.float()
                clip_ratio = float(getattr(self, "head_virtual_anchor_clip_ratio", 0.0) or 0.0)
                if clip_ratio > 0.0 and gain > 0.0:
                    denom = base_out.float().norm().clamp_min(1e-6)
                    rel = delta.norm() / denom
                    max_rel = clip_ratio / gain
                    if rel > max_rel:
                        delta = delta * (max_rel / rel)
                anchor_feature = (base_out.float() + gain * delta).to(base_out.dtype)
                step_virtual_anchor_update(cache_dic=cache_dic, current=current, feature=anchor_feature)
                trace_name = "head_virtual_anchor_steps_uncond" if is_uncond else "head_virtual_anchor_steps_taken"
                trace = getattr(self, trace_name, None)
                if trace is None:
                    trace = []
                    setattr(self, trace_name, trace)
                trace.append(int(current["step"]))
                out = base_out
                hidden_states = out.reshape(batch_size, -1, out.shape[-1])
                did_partial_anchor = True
            except Exception:
                did_partial_anchor = False
        if (
            not did_partial_anchor
            and partial_steps is not None
            and int(current["step"]) in partial_steps
            and partial_tail_blocks > 0
            and "partial_pre_tail_forecaster" in cache_dic["cache"]
        ):
            try:
                base_out = None
                if partial_blend_gain is not None:
                    base_out = step_taylor_formula(cache_dic=cache_dic, current=current)
                pre_tail = step_taylor_formula_for_key(
                    cache_dic=cache_dic, current=current, cache_key="partial_pre_tail_forecaster"
                )
                hidden_states = pre_tail.reshape(batch_size, -1, pre_tail.shape[-1])
                start_block = max(0, len(self.blocks) - partial_tail_blocks)
                for index_block in range(start_block, len(self.blocks)):
                    hidden_states = self.blocks[index_block](
                        hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                    )
                partial_out = hidden_states.reshape(-1, hidden_states.shape[-1]).unsqueeze(0)
                if base_out is not None:
                    gain = float(partial_blend_gain)
                    delta = partial_out.float() - base_out.float()
                    clip_ratio = float(getattr(self, "partial_anchor_clip_ratio", 0.0) or 0.0)
                    if clip_ratio > 0.0 and gain > 0.0:
                        denom = base_out.float().norm().clamp_min(1e-6)
                        rel = delta.norm() / denom
                        max_rel = clip_ratio / gain
                        if rel > max_rel:
                            delta = delta * (max_rel / rel)
                    out = (base_out.float() + gain * delta).to(base_out.dtype)
                else:
                    out = partial_out
                step_virtual_anchor_update(cache_dic=cache_dic, current=current, feature=out)
                trace_name = "partial_anchor_steps_uncond" if is_uncond else "partial_anchor_steps_taken"
                trace = getattr(self, trace_name, None)
                if trace is None:
                    trace = []
                    setattr(self, trace_name, trace)
                trace.append(int(current["step"]))
                hidden_states = out.reshape(batch_size, -1, out.shape[-1])
                did_partial_anchor = True
            except Exception:
                did_partial_anchor = False
        if not did_partial_anchor:
            out = step_taylor_formula(cache_dic=cache_dic, current=current)
            virtual_steps = getattr(self, "virtual_anchor_steps", None)
            if virtual_steps is not None and int(current["step"]) in virtual_steps:
                step_virtual_anchor_update(cache_dic=cache_dic, current=current, feature=out)
                trace_name = "virtual_anchor_steps_uncond" if is_uncond else "virtual_anchor_steps_taken"
                trace = getattr(self, trace_name, None)
                if trace is None:
                    trace = []
                    setattr(self, trace_name, trace)
                trace.append(int(current["step"]))
            hidden_states = out.reshape(batch_size, -1, out.shape[-1])  # [2, A, B]
    else:
        current["activated_steps"].append(current["step"])

        # 4. Transformer blocks
        partial_tail_blocks = int(getattr(self, "partial_anchor_tail_blocks", 0) or 0)
        head_blocks = int(getattr(self, "head_virtual_anchor_blocks", 0) or 0)
        pre_tail_hidden_states = None
        head_anchor_hidden_states = None
        if getattr(self, "seacache_spectrum", False):
            hidden_states = _seacache_run_blocks(
                self,
                hidden_states,
                encoder_hidden_states,
                timestep_proj,
                rotary_emb,
                temp_dict,
                current,
                is_uncond,
                (post_patch_num_frames, post_patch_height, post_patch_width),
            )
            feat = hidden_states.reshape(-1, hidden_states.shape[-1]).unsqueeze(0)
            step_derivative_approximation(cache_dic=cache_dic, current=current, feature=feat)
        elif getattr(self, "moba_cache", False) or getattr(self, "moba_cache_on_actual", False):
            hidden_states = _moba_run_blocks(
                self,
                hidden_states,
                encoder_hidden_states,
                timestep_proj,
                rotary_emb,
                temp_dict,
                current,
                is_uncond,
            )
            if getattr(self, "moba_cache_on_actual", False):
                feat = hidden_states.reshape(-1, hidden_states.shape[-1]).unsqueeze(0)
                step_derivative_approximation(cache_dic=cache_dic, current=current, feature=feat)
                if not is_uncond:
                    forecaster_info = cache_dic["cache"].get("forecaster")
                    if forecaster_info is not None and getattr(self, "smc_spectrum", False):
                        self.last_trust_trace = list(getattr(forecaster_info[1], "trust_trace", []))
        else:
            start_block = max(0, len(self.blocks) - partial_tail_blocks) if partial_tail_blocks > 0 else None
            for index_block, block in enumerate(self.blocks):
                if start_block is not None and index_block == start_block:
                    pre_tail_hidden_states = hidden_states
                hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)
                if head_blocks > 0 and index_block + 1 == min(head_blocks, len(self.blocks)):
                    head_anchor_hidden_states = hidden_states
            if pre_tail_hidden_states is not None:
                pre_tail_feat = pre_tail_hidden_states.reshape(-1, pre_tail_hidden_states.shape[-1]).unsqueeze(0)
                step_derivative_approximation_for_key(
                    cache_dic=cache_dic,
                    current=current,
                    feature=pre_tail_feat,
                    cache_key="partial_pre_tail_forecaster",
                )
            
            feat = hidden_states.reshape(-1, hidden_states.shape[-1]).unsqueeze(0)  # [1, 2A, B]
            if head_anchor_hidden_states is not None:
                head_feat = head_anchor_hidden_states.reshape(-1, head_anchor_hidden_states.shape[-1]).unsqueeze(0)
                step_derivative_approximation_for_key(
                    cache_dic=cache_dic,
                    current=current,
                    feature=feat - head_feat,
                    cache_key="head_to_final_residual_forecaster",
                )
            if not getattr(self, "velocity_skip_enabled", False):
                step_derivative_approximation(cache_dic=cache_dic, current=current, feature=feat)
            if not is_uncond and not getattr(self, "velocity_skip_enabled", False):
                forecaster_info = cache_dic["cache"].get("forecaster")
                if forecaster_info is not None:
                    if getattr(self, "adaptive_spectrum", False):
                        self.last_adaptive_weight_trace = list(getattr(forecaster_info[1], "weight_trace", []))
                    if getattr(self, "smc_spectrum", False):
                        self.last_trust_trace = list(getattr(forecaster_info[1], "trust_trace", []))
                    if getattr(self, "residual_spectrum", False):
                        self.last_residual_trace = list(getattr(forecaster_info[1], "residual_trace", []))


    # VELO_HTS_ANCHOR_20260823
    #
    # Head-Transport Shrink (HTS) causal pilot.
    #
    # Store the FINAL transformer feature immediately BEFORE
    # Wan's timestep-conditioned output head on REAL model calls.
    #
    # cond / uncond are stored separately because CFG is formed
    # only after the two model branches.
    #
    # Default OFF => zero memory / behavior change.
    _velo_hts_env = __import__("os").environ
    # VELO_NARROW_RAVR_OBSERVER_FIX_20260824
    _velo_htr_observer_active = (
        _velo_hts_env.get("VELO_HTR_ENABLE", "0") == "1"
        or _velo_hts_env.get("VELO_HTR_TRACE", "0") == "1"
        or _velo_hts_env.get("VELO_NARROW_RAVR_ENABLE", "0") == "1"
    )

    _velo_hts_active = (
        _velo_hts_env.get("VELO_HTS_ENABLE", "0") == "1"
        or _velo_hts_env.get("VELO_HTS_TRACE", "0") == "1"
        or _velo_htr_observer_active
    )

    if (
        _velo_hts_active
        and bool(getattr(self, "velocity_skip_enabled", False))
        and bool(actual_forward)
    ):
        _velo_hts_branch = "uncond" if is_uncond else "cond"

        # Narrow-RAVR/HTR observer needs two consecutive REAL
        # pre-output-head hidden anchors. Move the old current
        # anchor into the previous slot before updating current.
        if _velo_htr_observer_active:
            _old_h = getattr(
                self,
                f"_velo_hts_anchor_hidden_{_velo_hts_branch}",
                None,
            )
            _old_s = getattr(
                self,
                f"_velo_hts_anchor_step_{_velo_hts_branch}",
                None,
            )
            _old_c = getattr(
                self,
                f"_velo_hts_anchor_coord_{_velo_hts_branch}",
                None,
            )

            if (
                _old_h is not None
                and _old_s is not None
                and _old_c is not None
            ):
                setattr(
                    self,
                    f"_velo_htr_prev_hidden_{_velo_hts_branch}",
                    _old_h,
                )
                setattr(
                    self,
                    f"_velo_htr_prev_step_{_velo_hts_branch}",
                    int(_old_s),
                )
                setattr(
                    self,
                    f"_velo_htr_prev_coord_{_velo_hts_branch}",
                    float(_old_c),
                )

        setattr(
            self,
            f"_velo_hts_anchor_hidden_{_velo_hts_branch}",
            hidden_states.detach(),
        )
        setattr(
            self,
            f"_velo_hts_anchor_step_{_velo_hts_branch}",
            int(executed_step),
        )
        setattr(
            self,
            f"_velo_hts_anchor_coord_{_velo_hts_branch}",
            float(
                scheduler_coord
                if scheduler_coord is not None
                else executed_step
            ),
        )

    # 5. Output norm, projection & unpatchify
    shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)

    # Move the shift and scale tensors to the same device as hidden_states.
    # When using multi-GPU inference via accelerate these will be on the
    # first device rather than the last device, which hidden_states ends up
    # on.
    shift = shift.to(hidden_states.device)
    scale = scale.to(hidden_states.device)

    hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    hidden_states = self.proj_out(hidden_states)

    hidden_states = hidden_states.reshape(
        batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
    )
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    output = _dss_apply_student(self, output, current, actual_forward, is_uncond)
    _dss_save_trace(self, output, current, actual_forward, is_uncond)

    if USE_PEFT_BACKEND:
        # remove `lora_scale` from each PEFT layer
        unscale_lora_layers(self, lora_scale)
    
    ######## HERE!!!!!!
    # Preserve the legacy "next step" convention while keeping the executed
    # step tied to the scheduler loop rather than to the number of model calls.
    temp_dict["current"]["step"] = executed_step + 1

    ### set the variables back
    if not is_uncond:
        self.cnt = cur_cnt
        self.num_consecutive_cached_steps = cur_num_consecutive_cached_steps
        self.curr_ws = cur_curr_ws
        self.actual_forward_counter = cur_actual_forward_counter
        self.last_actual_forward_cond = bool(actual_forward)
        self.last_forward_step_cond = executed_step
        self.last_activation_reason_cond = activation_reason
    else:
        self.cnt_uncond = cur_cnt
        self.num_consecutive_cached_steps_uncond = cur_num_consecutive_cached_steps
        self.curr_ws_uncond = cur_curr_ws
        self.actual_forward_counter_uncond = cur_actual_forward_counter
        self.last_actual_forward_uncond = bool(actual_forward)
        self.last_forward_step_uncond = executed_step
        self.last_activation_reason_uncond = activation_reason

    if not return_dict:
        return (output, temp_dict)

    return Transformer2DModelOutput(sample=output)