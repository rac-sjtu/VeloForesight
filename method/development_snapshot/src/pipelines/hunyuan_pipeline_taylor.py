from diffusers.pipelines.hunyuan_video.pipeline_hunyuan_video import *

def _latent_feedback_low_frequency(x: torch.Tensor, ratio: float) -> torch.Tensor:
    """Keep only spatial low-frequency residual components for stable denoising feedback."""
    ratio = max(0.01, min(float(ratio), 1.0))
    if ratio >= 0.999 or x.ndim < 4:
        return x
    xf = x.to(torch.float32)
    try:
        freq = torch.fft.rfftn(xf, dim=(-2, -1), norm="ortho")
        keep = torch.zeros_like(freq)
        h_cut = max(1, int(torch.ceil(torch.tensor(freq.shape[-2] * ratio)).item()))
        w_cut = max(1, int(torch.ceil(torch.tensor(freq.shape[-1] * ratio)).item()))
        keep[..., :h_cut, :w_cut] = freq[..., :h_cut, :w_cut]
        low = torch.fft.irfftn(keep, s=xf.shape[-2:], dim=(-2, -1), norm="ortho")
        return low.to(dtype=x.dtype)
    except Exception:
        return x


def _latent_feedback_high_frequency(x: torch.Tensor, ratio: float) -> torch.Tensor:
    ratio = max(0.01, min(float(ratio), 1.0))
    if ratio >= 0.999 or x.ndim < 4:
        return torch.zeros_like(x)
    low = _latent_feedback_low_frequency(x, ratio).to(dtype=x.dtype)
    return x - low


def _latent_feedback_predict(history, step: int):
    if not history:
        return None
    if len(history) == 1:
        return history[-1][1]
    s0, y0 = history[-2]
    s1, y1 = history[-1]
    denom = max(int(s1) - int(s0), 1)
    k = float(int(step) - int(s1)) / float(denom)
    return y1 + k * (y1 - y0)


def _latent_feedback_apply(transformer, noise_pred: torch.Tensor, step: int, actual_forward: bool) -> torch.Tensor:
    if not bool(getattr(transformer, "latent_feedback_enabled", False)):
        return noise_pred
    state = getattr(transformer, "latent_feedback_state", None)
    if state is None:
        state = {"history": [], "residual_ema": None, "reliability": 0.0, "last_actual_step": None}
        transformer.latent_feedback_state = state
    trace = getattr(transformer, "latent_feedback_trace", None)
    if trace is None:
        trace = []
        transformer.latent_feedback_trace = trace

    beta = float(getattr(transformer, "latent_feedback_beta", 0.75))
    gain_base = float(getattr(transformer, "latent_feedback_gain", 0.35))
    clip_ratio = float(getattr(transformer, "latent_feedback_clip_ratio", 0.025) or 0.0)
    low_ratio = float(getattr(transformer, "latent_feedback_low_freq_ratio", 0.25))
    min_gap = int(getattr(transformer, "latent_feedback_min_gap", 1))
    decay_const = max(float(getattr(transformer, "latent_feedback_decay", 8.0)), 1e-6)
    min_alignment = float(getattr(transformer, "latent_feedback_min_alignment", -0.05))
    trace_mode = str(getattr(transformer, "latent_feedback_trace_mode", "full") or "full").lower()
    full_trace = trace_mode == "full"

    step = int(step)
    base = noise_pred.detach().to(torch.float32)
    history = state.setdefault("history", [])
    if actual_forward:
        pred = _latent_feedback_predict(history, step)
        if pred is not None:
            pred = pred.to(device=base.device, dtype=base.dtype)
            residual = base - pred
            residual = _latent_feedback_low_frequency(residual, low_ratio).to(torch.float32)
            denom = base.norm(p=2).clamp_min(1e-6)
            residual_rel_t = residual.norm(p=2) / denom
            stored_rel_t = residual_rel_t
            if clip_ratio > 0.0 and gain_base > 0.0:
                state_clip = clip_ratio / max(gain_base * 0.75, 1e-6)
                scale = torch.clamp(
                    torch.as_tensor(state_clip, device=residual.device, dtype=residual.dtype)
                    / residual_rel_t.clamp_min(1e-8),
                    max=1.0,
                )
                residual = residual * scale
                stored_rel_t = torch.minimum(
                    residual_rel_t,
                    torch.as_tensor(state_clip, device=residual.device, dtype=residual.dtype),
                )
            ema = state.get("residual_ema")
            alignment = 1.0
            if ema is not None:
                ema_f = ema.to(device=base.device, dtype=torch.float32)
                alignment = float(torch.nn.functional.cosine_similarity(
                    residual.reshape(1, -1), ema_f.reshape(1, -1), dim=1
                ).detach().cpu())
            if alignment >= min_alignment:
                if ema is None:
                    state["residual_ema"] = residual.detach().to(torch.float32)
                    state["reliability"] = 0.5
                else:
                    align_score = max(0.0, min(1.0, 0.5 * (alignment + 1.0)))
                    state["residual_ema"] = (beta * ema.to(device=base.device, dtype=torch.float32) + (1.0 - beta) * residual).detach()
                    state["reliability"] = beta * float(state.get("reliability", 0.0)) + (1.0 - beta) * align_score
            else:
                state["reliability"] = beta * float(state.get("reliability", 0.0))
            state["calibrate_count"] = int(state.get("calibrate_count", 0)) + 1
            if full_trace:
                trace.append({
                    "step": step,
                    "event": "calibrate",
                    "residual_rel_l2": float(residual_rel_t.detach().cpu()),
                    "stored_residual_rel_l2": float(stored_rel_t.detach().cpu()),
                    "alignment": float(alignment),
                    "reliability": float(state.get("reliability", 0.0)),
                })
        history.append((step, base.detach()))
        if len(history) > 2:
            del history[:-2]
        state["last_actual_step"] = step
        return noise_pred

    ema = state.get("residual_ema")
    last_actual = state.get("last_actual_step")
    reliability = max(0.0, min(1.0, float(state.get("reliability", 0.0))))
    if ema is None or last_actual is None or reliability <= 0.0:
        return noise_pred
    gap = step - int(last_actual)
    if gap < min_gap:
        return noise_pred
    decay = 1.0 / (1.0 + max(float(gap), 0.0) / decay_const)
    applied_gain = gain_base * reliability * decay
    if applied_gain <= 0.0:
        return noise_pred
    delta = ema.to(device=base.device, dtype=torch.float32) * float(applied_gain)
    base_norm = base.norm(p=2).clamp_min(1e-6)
    delta_rel_t = delta.norm(p=2) / base_norm
    if clip_ratio > 0.0:
        scale = torch.clamp(
            torch.as_tensor(clip_ratio, device=delta.device, dtype=delta.dtype)
            / delta_rel_t.clamp_min(1e-8),
            max=1.0,
        )
        delta = delta * scale
    corrected = (base + delta).to(dtype=noise_pred.dtype)
    state["apply_count"] = int(state.get("apply_count", 0)) + 1
    if full_trace:
        delta_rel = float(delta_rel_t.detach().cpu())
        clipped = bool(clip_ratio > 0.0 and delta_rel > clip_ratio)
        trace.append({
            "step": step,
            "event": "apply",
            "gap": int(gap),
            "gain": float(applied_gain),
            "delta_rel_l2": float(min(delta_rel, clip_ratio) if clip_ratio > 0.0 else delta_rel),
            "reliability": float(reliability),
            "clipped": clipped,
        })
    return corrected


def _velocity_skip_clip_relative(
    delta: torch.Tensor,
    base: torch.Tensor,
    clip_ratio: float,
) -> tuple[torch.Tensor, float, bool]:
    denom = base.to(torch.float32).norm(p=2).clamp_min(1e-6)
    rel_t = delta.to(torch.float32).norm(p=2) / denom
    rel = float(rel_t.detach().cpu())
    if clip_ratio <= 0.0 or rel <= clip_ratio:
        return delta, rel, False
    scale = torch.as_tensor(clip_ratio, device=delta.device, dtype=torch.float32) / rel_t.clamp_min(1e-8)
    return (delta.to(torch.float32) * scale).to(delta.dtype), float(clip_ratio), True


def _velocity_skip_update_ema(
    state: dict,
    value: torch.Tensor,
    base: torch.Tensor,
    ema_key: str,
    reliability_key: str,
    beta: float,
    gain: float,
    clip_ratio: float,
    min_alignment: float,
) -> dict:
    denom = base.norm(p=2).clamp_min(1e-6)
    rel_t = value.norm(p=2) / denom
    rel = float(rel_t.detach().cpu())
    value_for_update = value
    stored_rel = rel
    if clip_ratio > 0.0 and gain > 0.0:
        state_clip = clip_ratio / max(gain * 0.75, 1e-6)
        if rel > state_clip:
            value_for_update = value * (state_clip / rel)
            stored_rel = state_clip

    ema = state.get(ema_key)
    alignment = 1.0
    if ema is not None:
        ema_f = ema.to(device=base.device, dtype=torch.float32)
        alignment = float(torch.nn.functional.cosine_similarity(
            value_for_update.reshape(1, -1), ema_f.reshape(1, -1), dim=1
        ).detach().cpu())

    if alignment >= min_alignment:
        if ema is None:
            state[ema_key] = value_for_update.detach().to(torch.float32)
            state[reliability_key] = 0.5
        else:
            align_score = max(0.0, min(1.0, 0.5 * (alignment + 1.0)))
            state[ema_key] = (
                beta * ema.to(device=base.device, dtype=torch.float32) + (1.0 - beta) * value_for_update
            ).detach()
            state[reliability_key] = beta * float(state.get(reliability_key, 0.0)) + (1.0 - beta) * align_score
    else:
        state[reliability_key] = beta * float(state.get(reliability_key, 0.0))

    return {
        "rel_l2": rel,
        "stored_rel_l2": float(stored_rel),
        "alignment": float(alignment),
        "reliability": float(state.get(reliability_key, 0.0)),
    }


def _velocity_skip_raw_kwargs(transformer) -> dict:
    return {
        "predictor": str(getattr(transformer, "velocity_skip_predictor", "linear") or "linear"),
        "blend": float(getattr(transformer, "velocity_skip_blend", 0.35)),
        "forecast_clip_ratio": float(getattr(transformer, "velocity_skip_forecast_clip_ratio", 0.0) or 0.0),
        "curvature_gain": float(getattr(transformer, "velocity_skip_curvature_gain", 0.0) or 0.0),
        "curvature_clip_ratio": float(getattr(transformer, "velocity_skip_curvature_clip_ratio", 0.0) or 0.0),
        "curvature_decay": float(getattr(transformer, "velocity_skip_curvature_decay", 12.0) or 12.0),
        "forecast_low_freq_ratio": float(getattr(transformer, "velocity_skip_forecast_low_freq_ratio", 1.0) or 1.0),
    }


def _velocity_skip_predict_raw(
    history,
    step: int,
    blend: float = 0.35,
    predictor: str = "linear",
    forecast_clip_ratio: float = 0.0,
    curvature_gain: float = 0.0,
    curvature_clip_ratio: float = 0.0,
    curvature_decay: float = 12.0,
    forecast_low_freq_ratio: float = 1.0,
):
    if not history:
        return None, None
    if len(history) == 1:
        return history[-1][1], {"k": 0.0, "source_gap": 0, "mode": "hold"}

    blend = max(0.0, min(float(blend), 1.0))
    predictor = str(predictor or "linear").lower()
    s0, y0 = history[-2]
    s1, y1 = history[-1]
    denom = max(int(s1) - int(s0), 1)
    dt = max(int(step) - int(s1), 0)
    k = float(dt) / float(denom)
    linear_delta = blend * k * (y1 - y0)
    linear_delta = _latent_feedback_low_frequency(linear_delta, forecast_low_freq_ratio)
    linear_delta, linear_rel, linear_clipped = _velocity_skip_clip_relative(
        linear_delta,
        y1,
        max(float(forecast_clip_ratio), 0.0),
    )
    pred = y1 + linear_delta
    info = {
        "k": k,
        "source_gap": denom,
        "mode": "blend_linear",
        "forecast_rel_l2": float(linear_rel),
        "forecast_clipped": bool(linear_clipped),
        "curvature_rel_l2": 0.0,
        "curvature_clipped": False,
    }

    if predictor in {"curvature", "quadratic", "sccv"} and len(history) >= 3 and curvature_gain != 0.0:
        s_prev, y_prev = history[-3]
        h_prev = max(int(s0) - int(s_prev), 1)
        prev_slope_delta = (float(denom) / float(h_prev)) * (y0 - y_prev)
        second_delta = (y1 - y0) - prev_slope_delta
        curvature_delta = 0.5 * (k ** 2) * second_delta
        decay = 1.0 / (1.0 + float(dt) / max(float(curvature_decay), 1e-6))
        curvature_delta = curvature_delta * float(curvature_gain) * float(decay)
        curvature_delta = _latent_feedback_low_frequency(curvature_delta, forecast_low_freq_ratio)
        curvature_delta, curvature_rel, curvature_clipped = _velocity_skip_clip_relative(
            curvature_delta,
            pred,
            max(float(curvature_clip_ratio), 0.0),
        )
        pred = pred + curvature_delta.to(pred.dtype)
        info.update({
            "mode": "self_calibrated_curvature",
            "curvature_rel_l2": float(curvature_rel),
            "curvature_clipped": bool(curvature_clipped),
        })
    return pred, info


def _velocity_skip_state(transformer):
    state = getattr(transformer, "velocity_skip_state", None)
    if state is None:
        state = {
            "history": [],
            "residual_ema": None,
            "detail_ema": None,
            "reliability": 0.0,
            "detail_reliability": 0.0,
            "last_actual_step": None,
            "actual_steps": [],
            "dynamic_anchor_steps": [],
            "skipped_steps": [],
            "apply_count": 0,
            "calibrate_count": 0,
            "last_residual_rel_l2": 0.0,
            "last_stored_residual_rel_l2": 0.0,
            "last_residual_alignment": 1.0,
        }
        transformer.velocity_skip_state = state
    trace = getattr(transformer, "velocity_skip_trace", None)
    if trace is None:
        trace = []
        transformer.velocity_skip_trace = trace
    return state, trace


def _velocity_skip_clip(delta: torch.Tensor, base: torch.Tensor, clip_ratio: float) -> tuple[torch.Tensor, float, bool]:
    return _velocity_skip_clip_relative(delta, base, clip_ratio)


def _velocity_skip_calibrate(transformer, noise_pred: torch.Tensor, step: int) -> None:
    if not bool(getattr(transformer, "velocity_skip_enabled", False)):
        return
    state, trace = _velocity_skip_state(transformer)
    history = state.setdefault("history", [])
    trace_mode = str(getattr(transformer, "velocity_skip_trace_mode", "summary") or "summary").lower()
    full_trace = trace_mode == "full"
    base = noise_pred.detach().to(torch.float32)

    pred, info = _velocity_skip_predict_raw(history, step, **_velocity_skip_raw_kwargs(transformer))
    if pred is not None:
        pred = pred.to(device=base.device, dtype=base.dtype)
        residual_raw = base - pred
        residual = residual_raw
        residual = _latent_feedback_low_frequency(
            residual,
            float(getattr(transformer, "velocity_skip_low_freq_ratio", 1.0)),
        ).to(torch.float32)
        gain = max(float(getattr(transformer, "velocity_skip_residual_gain", 0.35)), 1e-6)
        clip_ratio = float(getattr(transformer, "velocity_skip_clip_ratio", 0.025) or 0.0)
        beta = float(getattr(transformer, "velocity_skip_residual_beta", 0.8))
        min_alignment = float(getattr(transformer, "velocity_skip_min_alignment", -0.05))
        residual_info = _velocity_skip_update_ema(
            state,
            residual,
            base,
            "residual_ema",
            "reliability",
            beta,
            gain,
            clip_ratio,
            min_alignment,
        )
        state["last_residual_rel_l2"] = float(residual_info["rel_l2"])
        state["last_stored_residual_rel_l2"] = float(residual_info["stored_rel_l2"])
        state["last_residual_alignment"] = float(residual_info["alignment"])
        detail_info = None
        if bool(getattr(transformer, "velocity_skip_detail_feedback", False)):
            detail = _latent_feedback_high_frequency(
                residual_raw,
                float(getattr(transformer, "velocity_skip_detail_freq_ratio", 0.65)),
            ).to(torch.float32)
            detail_info = _velocity_skip_update_ema(
                state,
                detail,
                base,
                "detail_ema",
                "detail_reliability",
                float(getattr(transformer, "velocity_skip_detail_beta", beta)),
                max(float(getattr(transformer, "velocity_skip_detail_gain", 0.18)), 1e-6),
                float(getattr(transformer, "velocity_skip_detail_clip_ratio", 0.006) or 0.0),
                float(getattr(transformer, "velocity_skip_detail_min_alignment", min_alignment)),
            )
        state["calibrate_count"] = int(state.get("calibrate_count", 0)) + 1
        if full_trace:
            trace.append({
                "step": int(step),
                "event": "calibrate",
                "mode": info.get("mode") if info else None,
                "k": info.get("k") if info else None,
                "residual_rel_l2": residual_info["rel_l2"],
                "stored_residual_rel_l2": residual_info["stored_rel_l2"],
                "alignment": residual_info["alignment"],
                "reliability": float(state.get("reliability", 0.0)),
                "detail_rel_l2": detail_info["rel_l2"] if detail_info is not None else None,
                "detail_stored_rel_l2": detail_info["stored_rel_l2"] if detail_info is not None else None,
                "detail_alignment": detail_info["alignment"] if detail_info is not None else None,
                "detail_reliability": float(state.get("detail_reliability", 0.0)),
            })

    history.append((int(step), base.detach()))
    max_history = max(2, int(getattr(transformer, "velocity_skip_history", 2)))
    if len(history) > max_history:
        del history[:-max_history]
    state["last_actual_step"] = int(step)
    state.setdefault("actual_steps", []).append(int(step))


def _velocity_skip_should_dynamic_anchor(transformer, step: int) -> bool:
    steps = getattr(transformer, "velocity_skip_dynamic_anchor_steps", None)
    if not steps or int(step) not in steps:
        return False

    state, trace = _velocity_skip_state(transformer)
    last_actual = state.get("last_actual_step")
    min_gap = int(getattr(transformer, "velocity_skip_dynamic_anchor_min_gap", 8))
    if last_actual is None or int(step) - int(last_actual) < min_gap:
        return False

    min_calibrations = int(getattr(transformer, "velocity_skip_dynamic_anchor_min_calibrations", 4))
    if int(state.get("calibrate_count", 0)) < min_calibrations:
        return False

    reliability = max(0.0, min(1.0, float(state.get("reliability", 0.0))))
    max_reliability = float(getattr(transformer, "velocity_skip_dynamic_anchor_max_reliability", 0.0))
    residual_rel = float(state.get("last_residual_rel_l2", 0.0))
    min_residual_rel = float(getattr(transformer, "velocity_skip_dynamic_anchor_min_residual_rel", 0.0))
    trigger = reliability <= max_reliability and residual_rel >= min_residual_rel
    if not trigger:
        return False

    state.setdefault("dynamic_anchor_steps", []).append(int(step))
    trace_mode = str(getattr(transformer, "velocity_skip_trace_mode", "summary") or "summary").lower()
    if trace_mode == "full":
        trace.append({
            "step": int(step),
            "event": "dynamic_anchor",
            "reliability": float(reliability),
            "max_reliability": float(max_reliability),
            "residual_rel_l2": float(residual_rel),
            "min_residual_rel": float(min_residual_rel),
            "last_actual_step": int(last_actual),
        })
    return True


def _velocity_skip_predict(transformer, step: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    state, trace = _velocity_skip_state(transformer)
    pred, info = _velocity_skip_predict_raw(
        state.get("history", []),
        step,
        **_velocity_skip_raw_kwargs(transformer),
    )
    if pred is None:
        raise RuntimeError("velocity_skip requested before any actual velocity is available")
    pred = pred.to(device=device, dtype=torch.float32)
    raw = pred
    ema = state.get("residual_ema")
    reliability = max(0.0, min(1.0, float(state.get("reliability", 0.0))))
    gain_base = float(getattr(transformer, "velocity_skip_residual_gain", 0.35))
    last_actual = state.get("last_actual_step")
    applied_gain = 0.0
    applied_detail_gain = 0.0
    residual_rel = 0.0
    detail_rel = 0.0
    clipped = False
    detail_clipped = False
    if ema is not None and reliability > 0.0 and last_actual is not None:
        gap = max(int(step) - int(last_actual), 0)
        decay = 1.0 / (1.0 + float(gap) / max(float(getattr(transformer, "velocity_skip_decay", 8.0)), 1e-6))
        applied_gain = gain_base * reliability * decay
        if applied_gain > 0.0:
            delta = ema.to(device=device, dtype=torch.float32) * float(applied_gain)
            delta, residual_rel, clipped = _velocity_skip_clip(
                delta,
                raw,
                float(getattr(transformer, "velocity_skip_clip_ratio", 0.025) or 0.0),
            )
            pred = raw + delta.to(torch.float32)
    detail_ema = state.get("detail_ema")
    detail_reliability = max(0.0, min(1.0, float(state.get("detail_reliability", 0.0))))
    if (
        bool(getattr(transformer, "velocity_skip_detail_feedback", False))
        and detail_ema is not None
        and detail_reliability > 0.0
        and last_actual is not None
    ):
        gap = max(int(step) - int(last_actual), 0)
        decay = 1.0 / (
            1.0 + float(gap) / max(float(getattr(transformer, "velocity_skip_detail_decay", 6.0)), 1e-6)
        )
        applied_detail_gain = (
            float(getattr(transformer, "velocity_skip_detail_gain", 0.18)) * detail_reliability * decay
        )
        if applied_detail_gain > 0.0:
            detail_delta = detail_ema.to(device=device, dtype=torch.float32) * float(applied_detail_gain)
            detail_delta, detail_rel, detail_clipped = _velocity_skip_clip(
                detail_delta,
                pred,
                float(getattr(transformer, "velocity_skip_detail_clip_ratio", 0.006) or 0.0),
            )
            pred = pred + detail_delta.to(torch.float32)
    state["apply_count"] = int(state.get("apply_count", 0)) + 1
    state.setdefault("skipped_steps", []).append(int(step))
    trace_mode = str(getattr(transformer, "velocity_skip_trace_mode", "summary") or "summary").lower()
    if trace_mode == "full":
        trace.append({
            "step": int(step),
            "event": "skip",
            "mode": info.get("mode") if info else None,
            "k": info.get("k") if info else None,
            "gain": float(applied_gain),
            "detail_gain": float(applied_detail_gain),
            "delta_rel_l2": float(residual_rel),
            "detail_delta_rel_l2": float(detail_rel),
            "reliability": float(reliability),
            "detail_reliability": float(detail_reliability),
            "clipped": bool(clipped),
            "detail_clipped": bool(detail_clipped),
        })
    return pred.to(dtype=dtype)


@torch.no_grad()
def our_hunyuan_call(
    self,
    prompt: Union[str, List[str]] = None,
    prompt_2: Union[str, List[str]] = None,
    negative_prompt: Union[str, List[str]] = None,
    negative_prompt_2: Union[str, List[str]] = None,
    height: int = 720,
    width: int = 1280,
    num_frames: int = 129,
    num_inference_steps: int = 50,
    sigmas: List[float] = None,
    true_cfg_scale: float = 1.0,
    guidance_scale: float = 6.0,
    num_videos_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.Tensor] = None,
    prompt_embeds: Optional[torch.Tensor] = None,
    pooled_prompt_embeds: Optional[torch.Tensor] = None,
    prompt_attention_mask: Optional[torch.Tensor] = None,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    negative_pooled_prompt_embeds: Optional[torch.Tensor] = None,
    negative_prompt_attention_mask: Optional[torch.Tensor] = None,
    output_type: Optional[str] = "pil",
    return_dict: bool = True,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end: Optional[
        Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
    ] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    prompt_template: Dict[str, Any] = DEFAULT_PROMPT_TEMPLATE,
    max_sequence_length: int = 256,
):
    r"""
    The call function to the pipeline for generation.

    Args:
        prompt (`str` or `List[str]`, *optional*):
            The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
            instead.
        prompt_2 (`str` or `List[str]`, *optional*):
            The prompt or prompts to be sent to `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
            will be used instead.
        negative_prompt (`str` or `List[str]`, *optional*):
            The prompt or prompts not to guide the image generation. If not defined, one has to pass
            `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `true_cfg_scale` is
            not greater than `1`).
        negative_prompt_2 (`str` or `List[str]`, *optional*):
            The prompt or prompts not to guide the image generation to be sent to `tokenizer_2` and
            `text_encoder_2`. If not defined, `negative_prompt` is used in all the text-encoders.
        height (`int`, defaults to `720`):
            The height in pixels of the generated image.
        width (`int`, defaults to `1280`):
            The width in pixels of the generated image.
        num_frames (`int`, defaults to `129`):
            The number of frames in the generated video.
        num_inference_steps (`int`, defaults to `50`):
            The number of denoising steps. More denoising steps usually lead to a higher quality image at the
            expense of slower inference.
        sigmas (`List[float]`, *optional*):
            Custom sigmas to use for the denoising process with schedulers which support a `sigmas` argument in
            their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is passed
            will be used.
        true_cfg_scale (`float`, *optional*, defaults to 1.0):
            When > 1.0 and a provided `negative_prompt`, enables true classifier-free guidance.
        guidance_scale (`float`, defaults to `6.0`):
            Guidance scale as defined in [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
            `guidance_scale` is defined as `w` of equation 2. of [Imagen
            Paper](https://arxiv.org/pdf/2205.11487.pdf). Guidance scale is enabled by setting `guidance_scale >
            1`. Higher guidance scale encourages to generate images that are closely linked to the text `prompt`,
            usually at the expense of lower image quality. Note that the only available HunyuanVideo model is
            CFG-distilled, which means that traditional guidance between unconditional and conditional latent is
            not applied.
        num_videos_per_prompt (`int`, *optional*, defaults to 1):
            The number of images to generate per prompt.
        generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
            A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
            generation deterministic.
        latents (`torch.Tensor`, *optional*):
            Pre-generated noisy latents sampled from a Gaussian distribution, to be used as inputs for image
            generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
            tensor is generated by sampling using the supplied random `generator`.
        prompt_embeds (`torch.Tensor`, *optional*):
            Pre-generated text embeddings. Can be used to easily tweak text inputs (prompt weighting). If not
            provided, text embeddings are generated from the `prompt` input argument.
        pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
            Pre-generated pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting.
            If not provided, pooled text embeddings will be generated from `prompt` input argument.
        negative_prompt_embeds (`torch.FloatTensor`, *optional*):
            Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
            weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
            argument.
        negative_pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
            Pre-generated negative pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
            weighting. If not provided, pooled negative_prompt_embeds will be generated from `negative_prompt`
            input argument.
        output_type (`str`, *optional*, defaults to `"pil"`):
            The output format of the generated image. Choose between `PIL.Image` or `np.array`.
        return_dict (`bool`, *optional*, defaults to `True`):
            Whether or not to return a [`HunyuanVideoPipelineOutput`] instead of a plain tuple.
        attention_kwargs (`dict`, *optional*):
            A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
            `self.processor` in
            [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
        clip_skip (`int`, *optional*):
            Number of layers to be skipped from CLIP while computing the prompt embeddings. A value of 1 means that
            the output of the pre-final layer will be used for computing the prompt embeddings.
        callback_on_step_end (`Callable`, `PipelineCallback`, `MultiPipelineCallbacks`, *optional*):
            A function or a subclass of `PipelineCallback` or `MultiPipelineCallbacks` that is called at the end of
            each denoising step during the inference. with the following arguments: `callback_on_step_end(self:
            DiffusionPipeline, step: int, timestep: int, callback_kwargs: Dict)`. `callback_kwargs` will include a
            list of all tensors as specified by `callback_on_step_end_tensor_inputs`.
        callback_on_step_end_tensor_inputs (`List`, *optional*):
            The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
            will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
            `._callback_tensor_inputs` attribute of your pipeline class.

    Examples:

    Returns:
        [`~HunyuanVideoPipelineOutput`] or `tuple`:
            If `return_dict` is `True`, [`HunyuanVideoPipelineOutput`] is returned, otherwise a `tuple` is returned
            where the first element is a list with the generated images and the second element is a list of `bool`s
            indicating whether the corresponding generated image contains "not-safe-for-work" (nsfw) content.
    """

    if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
        callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

    # 1. Check inputs. Raise error if not correct
    self.check_inputs(
        prompt,
        prompt_2,
        height,
        width,
        prompt_embeds,
        callback_on_step_end_tensor_inputs,
        prompt_template,
    )

    has_neg_prompt = negative_prompt is not None or (
        negative_prompt_embeds is not None and negative_pooled_prompt_embeds is not None
    )
    do_true_cfg = true_cfg_scale > 1 and has_neg_prompt

    self._guidance_scale = guidance_scale
    self._attention_kwargs = attention_kwargs
    self._current_timestep = None
    self._interrupt = False

    device = self._execution_device

    # 2. Define call parameters
    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    # 3. Encode input prompt
    transformer_dtype = self.transformer.dtype
    prompt_embeds, pooled_prompt_embeds, prompt_attention_mask = self.encode_prompt(
        prompt=prompt,
        prompt_2=prompt_2,
        prompt_template=prompt_template,
        num_videos_per_prompt=num_videos_per_prompt,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        prompt_attention_mask=prompt_attention_mask,
        device=device,
        max_sequence_length=max_sequence_length,
    )
    prompt_embeds = prompt_embeds.to(transformer_dtype)
    prompt_attention_mask = prompt_attention_mask.to(transformer_dtype)
    pooled_prompt_embeds = pooled_prompt_embeds.to(transformer_dtype)

    if do_true_cfg:
        negative_prompt_embeds, negative_pooled_prompt_embeds, negative_prompt_attention_mask = self.encode_prompt(
            prompt=negative_prompt,
            prompt_2=negative_prompt_2,
            prompt_template=prompt_template,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=negative_pooled_prompt_embeds,
            prompt_attention_mask=negative_prompt_attention_mask,
            device=device,
            max_sequence_length=max_sequence_length,
        )
        negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)
        negative_prompt_attention_mask = negative_prompt_attention_mask.to(transformer_dtype)
        negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.to(transformer_dtype)

    # 4. Prepare timesteps
    sigmas = np.linspace(1.0, 0.0, num_inference_steps + 1)[:-1] if sigmas is None else sigmas
    timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, sigmas=sigmas)

    # 5. Prepare latent variables
    num_channels_latents = self.transformer.config.in_channels
    latents = self.prepare_latents(
        batch_size * num_videos_per_prompt,
        num_channels_latents,
        height,
        width,
        num_frames,
        torch.float32,
        device,
        generator,
        latents,
    )

    # 6. Prepare guidance condition
    guidance = torch.tensor([guidance_scale] * latents.shape[0], dtype=transformer_dtype, device=device) * 1000.0

    temp_dict = {}

    # 7. Denoising loop
    num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
    self._num_timesteps = len(timesteps)

    with self.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            if self.interrupt:
                continue

            self._current_timestep = t

            velocity_skip_enabled = bool(getattr(self.transformer, "velocity_skip_enabled", False))
            velocity_actual_steps = getattr(self.transformer, "velocity_skip_actual_steps", None)
            velocity_do_skip = (
                velocity_skip_enabled
                and velocity_actual_steps is not None
                and int(i) not in velocity_actual_steps
            )
            if velocity_do_skip and _velocity_skip_should_dynamic_anchor(self.transformer, int(i)):
                velocity_do_skip = False

            if velocity_do_skip:
                noise_pred = _velocity_skip_predict(
                    self.transformer, int(i), transformer_dtype, latents.device
                )
            else:
                latent_model_input = latents.to(transformer_dtype)
                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                noise_pred, temp_dict = self.transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds,
                    encoder_attention_mask=prompt_attention_mask,
                    pooled_projections=pooled_prompt_embeds,
                    guidance=guidance,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                    temp_dict=temp_dict,
                )

                if do_true_cfg:
                    raise NotImplementedError("TrueCFG is not supported yet.")

                
                noise_pred = _latent_feedback_apply(self.transformer, noise_pred, int(i), True)
                if velocity_skip_enabled:
                    _velocity_skip_calibrate(self.transformer, noise_pred, int(i))

            # compute the previous noisy sample x_t -> x_t-1
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            if callback_on_step_end is not None:
                callback_kwargs = {}
                for k in callback_on_step_end_tensor_inputs:
                    callback_kwargs[k] = locals()[k]
                callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                latents = callback_outputs.pop("latents", latents)
                prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

            # call the callback, if provided
            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                progress_bar.update()

            if XLA_AVAILABLE:
                xm.mark_step()

    self._current_timestep = None

    if not output_type == "latent":
        latents = latents.to(self.vae.dtype) / self.vae.config.scaling_factor
        video = self.vae.decode(latents, return_dict=False)[0]
        video = self.video_processor.postprocess_video(video, output_type=output_type)
    else:
        video = latents

    # Offload all models
    self.maybe_free_model_hooks()

    if not return_dict:
        return (video,)

    return HunyuanVideoPipelineOutput(frames=video)
