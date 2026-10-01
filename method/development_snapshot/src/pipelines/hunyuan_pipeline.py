# VELOFORESIGHT_HUNYUAN_SCHEDULER_COORD_V1
from diffusers.pipelines.hunyuan_video.pipeline_hunyuan_video import *
from pipelines.velocity_schedule import prepare_velocity_schedule

try:
    from utils.velocity_predictor_zoo import predict_from_state as _predict_velocity_zoo
except ImportError:
    from src.utils.velocity_predictor_zoo import predict_from_state as _predict_velocity_zoo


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
                    state["reliability"] = beta * float(state.get("reliability", 0.0)) + (1.0 - beta) *align_score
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


def _chebyshev_design(points: torch.Tensor, degree: int) -> torch.Tensor:
    """Return Chebyshev basis values [T_0(x), ..., T_degree(x)] for x in [-1, 1]."""
    degree = max(int(degree), 0)
    basis = [torch.ones_like(points)]
    if degree >= 1:
        basis.append(points)
    for _ in range(2, degree + 1):
        basis.append(2.0 * points * basis[-1] - basis[-2])
    return torch.stack(basis, dim=-1)


def _velocity_skip_predict_chebyshev(
    history,
    step: int,
    degree: int = 4,
    ridge: float = 0.1,
    time_min: float = 0.0,
    time_max: float = 49.0,
):
    """Forecast the scheduler output from *real anchor velocities* via Chebyshev ridge regression.

    ``history`` contains (sampling_step_index, real_noise_pred) pairs only. The caller deliberately
    never appends forecasts to this list, so this fit cannot self-train on its own errors.
    """
    if not history:
        return None, None
    if len(history) == 1:
        return history[-1][1], {
            "mode": "chebyshev_hold",
            "k": 0.0,
            "source_gap": 0,
            "cheb_degree": 0,
            "cheb_ridge": max(float(ridge), 0.0),
            "cheb_history": 1,
            "forecast_rel_l2": 0.0,
            "forecast_clipped": False,
            "curvature_rel_l2": 0.0,
            "curvature_clipped": False,
        }

    # A degree-d polynomial needs at least d + 1 anchors. Gracefully lower the degree during warm-up
    # instead of failing when a user supplies a different anchor schedule.
    requested_degree = max(int(degree), 0)
    effective_degree = min(requested_degree, len(history) - 1)
    if effective_degree == 0:
        return history[-1][1], {
            "mode": "chebyshev_hold",
            "k": 0.0,
            "source_gap": 0,
            "cheb_degree": 0,
            "cheb_ridge": max(float(ridge), 0.0),
            "cheb_history": len(history),
            "forecast_rel_l2": 0.0,
            "forecast_clipped": False,
            "curvature_rel_l2": 0.0,
            "curvature_clipped": False,
        }

    reference = history[-1][1]
    device = reference.device
    work_dtype = torch.float32
    # The least-squares system is tiny (at most 7 x 7 in the intended ablations),
    # but early anchors are close together in the global [0, 49] domain. Build and solve
    # that small system in fp64 for numerical stability; large velocity tensors stay fp32.
    fit_dtype = torch.float64
    hist_steps = torch.as_tensor(
        [int(s) for s, _ in history], device=device, dtype=fit_dtype
    )
    target_step = torch.as_tensor([float(step)], device=device, dtype=fit_dtype)

    # Use one fixed domain for the whole 50-step trajectory. Re-normalizing each rolling history
    # window would make the same physical timestep have a different Chebyshev coordinate later on.
    lo = float(time_min)
    hi = float(time_max)
    if hi <= lo:
        lo = float(torch.minimum(hist_steps.min(), target_step.min()).item())
        hi = float(torch.maximum(hist_steps.max(), target_step.max()).item())
    scale = max(hi - lo, 1e-6)
    x_hist = (2.0 * (hist_steps - lo) / scale - 1.0).clamp(-1.0, 1.0)
    x_target = (2.0 * (target_step - lo) / scale - 1.0).clamp(-1.0, 1.0)

    phi = _chebyshev_design(x_hist, effective_degree)        # [H, P]
    phi_target = _chebyshev_design(x_target, effective_degree)[0]  # [P]

    # Ridge solution C = (Phi^T Phi + lambda I)^(-1) Phi^T Y.
    # We first form weights w = phi_target^T (Phi^T Phi + lambda I)^(-1) Phi^T,
    # then combine cached velocity tensors as sum_i w_i * v_i. This avoids flattening or stacking
    # the large HunyuanVideo velocity tensors.
    p = effective_degree + 1
    gram = phi.transpose(0, 1) @ phi
    ridge_value = max(float(ridge), 0.0)
    if ridge_value > 0.0:
        gram = gram + ridge_value * torch.eye(p, device=device, dtype=fit_dtype)

    try:
        projection = torch.linalg.solve(gram, phi.transpose(0, 1))  # [P, H]
    except RuntimeError:
        # A zero-ridge or nearly repeated-anchor configuration can be rank deficient.
        projection = torch.linalg.pinv(phi)  # [P, H]

    weights = (phi_target @ projection).to(dtype=work_dtype)  # [H]
    pred = torch.zeros_like(reference, dtype=work_dtype)
    for idx, (_, velocity) in enumerate(history):
        pred = pred + weights[idx] * velocity.to(device=device, dtype=work_dtype)

    base = reference.to(device=device, dtype=work_dtype)
    denom = base.norm(p=2).clamp_min(1e-6)
    rel = float(((pred - base).norm(p=2) / denom).detach().cpu())
    previous_step = int(history[-1][0])
    previous_gap = max(previous_step - int(history[-2][0]), 1)
    k = float(max(int(step) - previous_step, 0)) / float(previous_gap)
    return pred.to(dtype=reference.dtype), {
        "mode": "chebyshev_ridge",
        "k": k,
        "source_gap": previous_gap,
        "cheb_degree": int(effective_degree),
        "cheb_ridge": ridge_value,
        "cheb_history": len(history),
        "forecast_rel_l2": rel,
        "forecast_clipped": False,
        "curvature_rel_l2": 0.0,
        "curvature_clipped": False,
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
        "cheb_degree": int(getattr(transformer, "velocity_skip_cheb_degree", 4) or 4),
        "cheb_ridge": float(getattr(transformer, "velocity_skip_cheb_ridge", 0.1) or 0.0),
        "cheb_time_min": float(getattr(transformer, "velocity_skip_cheb_time_min", 0.0) or 0.0),
        "cheb_time_max": float(getattr(transformer, "velocity_skip_cheb_time_max", 49.0) or 49.0),
        "d2_gain": float(getattr(transformer, "velocity_skip_d2_gain", 1.0) or 1.0),
        "d2_max_ratio": float(getattr(transformer, "velocity_skip_d2_max_ratio", 2.0) or 2.0),
    }


# VELOCITY_PREDICTOR_ABLATION_EXACT_V1
def _velocity_skip_predict_raw_legacy(
    history,
    step: int,
    blend: float = 0.35,
    predictor: str = "linear",
    forecast_clip_ratio: float = 0.0,
    curvature_gain: float = 0.0,
    curvature_clip_ratio: float = 0.0,
    curvature_decay: float = 12.0,
    forecast_low_freq_ratio: float = 1.0,
    cheb_degree: int = 4,
    cheb_ridge: float = 0.1,
    cheb_time_min: float = 0.0,
    cheb_time_max: float = 49.0,
    d2_gain: float = 1.0,
    d2_max_ratio: float = 2.0,
):
    if not history:
        return None, None
    if len(history) == 1:
        return history[-1][1], {"k": 0.0, "source_gap": 0, "mode": "hold"}

    blend = max(0.0, min(float(blend), 1.0))
    predictor = str(predictor or "linear").lower()
    if predictor in {"chebyshev", "cheb", "spectral"}:
        return _velocity_skip_predict_chebyshev(
            history=history,
            step=step,
            degree=cheb_degree,
            ridge=cheb_ridge,
            time_min=cheb_time_min,
            time_max=cheb_time_max,
        )

    # Fixed-anchor lightweight velocity-predictor ablation.
    # Only exact-anchor velocities stored in `history` are supplied.
    external_aliases = {
        "hold": "hold_last",
        "last": "hold_last",
        "zero_order": "hold_last",
        "taylor_2": "taylor2",
        "d2cache": "d2",
        "d2_velocity": "d2",
        "adams_bashforth": "ab3",
        "adams_bashforth_3": "ab3",
    }
    external_name = external_aliases.get(predictor, predictor)
    if external_name in {"hold_last", "taylor2", "d2", "ab3"}:
        reference = history[-1][1]
        external_pred = _predict_velocity_zoo(
            external_name,
            {"history": history},
            target_step=int(step),
            d2_gain=float(d2_gain),
            d2_max_ratio=float(d2_max_ratio),
            clip_ratio=0.0,
        ).to(device=reference.device, dtype=reference.dtype)

        # Keep compatibility with the existing frequency/clip controls.
        forecast_delta = external_pred.to(torch.float32) - reference.to(torch.float32)
        forecast_delta = _latent_feedback_low_frequency(
            forecast_delta,
            forecast_low_freq_ratio,
        ).to(reference.dtype)
        forecast_delta, forecast_rel, forecast_clipped = _velocity_skip_clip_relative(
            forecast_delta,
            reference,
            max(float(forecast_clip_ratio), 0.0),
        )
        pred = reference + forecast_delta.to(reference.dtype)

        previous_step = int(history[-1][0])
        previous_gap = (
            max(previous_step - int(history[-2][0]), 1)
            if len(history) >= 2
            else 0
        )
        dt = max(int(step) - previous_step, 0)
        k = float(dt) / float(previous_gap) if previous_gap > 0 else 0.0
        return pred, {
            "k": k,
            "source_gap": previous_gap,
            "mode": external_name,
            "forecast_rel_l2": float(forecast_rel),
            "forecast_clipped": bool(forecast_clipped),
            "curvature_rel_l2": 0.0,
            "curvature_clipped": False,
        }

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


def _velocity_history_item(item):
    if len(item) == 3:
        step, coord, value = item
        return int(step), float(coord), value
    if len(item) == 2:
        step, value = item
        return int(step), float(step), value
    raise ValueError(f"Unsupported velocity history item: {item!r}")


def _velocity_skip_predict_raw(
    history,
    step: int,
    coord: Optional[float] = None,
    **kwargs,
):
    # coord=None preserves the exact legacy Hunyuan predictor.
    if coord is None:
        return _velocity_skip_predict_raw_legacy(history, step, **kwargs)

    predictor = str(kwargs.get("predictor", "linear") or "linear").lower()
    if predictor not in {"linear", "curvature", "quadratic", "sccv"}:
        legacy_history = [(int(item[0]), item[-1]) for item in history]
        return _velocity_skip_predict_raw_legacy(
            legacy_history,
            step,
            **kwargs,
        )

    if not history:
        return None, None

    blend = max(0.0, min(float(kwargs.get("blend", 0.35)), 1.0))
    forecast_clip_ratio = float(kwargs.get("forecast_clip_ratio", 0.0))
    curvature_gain = float(kwargs.get("curvature_gain", 0.0))
    curvature_clip_ratio = float(kwargs.get("curvature_clip_ratio", 0.0))
    curvature_decay = float(kwargs.get("curvature_decay", 12.0))
    forecast_low_freq_ratio = float(
        kwargs.get("forecast_low_freq_ratio", 1.0)
    )

    step = int(step)
    coord = float(coord)

    if len(history) == 1:
        _, c1, y1 = _velocity_history_item(history[-1])
        return y1, {
            "k": 0.0,
            "source_gap": 0,
            "source_gap_coord": 0.0,
            "target_gap_coord": max(coord - c1, 0.0),
            "mode": "hold",
        }

    s0, c0, y0 = _velocity_history_item(history[-2])
    s1, c1, y1 = _velocity_history_item(history[-1])

    source_gap_coord = max(float(c1 - c0), 1e-8)
    target_gap_coord = max(float(coord - c1), 0.0)
    source_gap_steps = max(int(s1) - int(s0), 1)
    target_gap_steps = max(step - int(s1), 0)
    k = target_gap_coord / source_gap_coord

    current_slope = (y1 - y0) / source_gap_coord
    linear_delta = blend * target_gap_coord * current_slope
    linear_delta = _latent_feedback_low_frequency(
        linear_delta,
        forecast_low_freq_ratio,
    )
    linear_delta, linear_rel, linear_clipped = (
        _velocity_skip_clip_relative(
            linear_delta,
            y1,
            max(forecast_clip_ratio, 0.0),
        )
    )
    pred = y1 + linear_delta
    info = {
        "k": float(k),
        "source_gap": int(source_gap_steps),
        "source_gap_coord": float(source_gap_coord),
        "target_gap_coord": float(target_gap_coord),
        "mode": "scheduler_normalized_linear",
        "forecast_rel_l2": float(linear_rel),
        "forecast_clipped": bool(linear_clipped),
        "curvature_rel_l2": 0.0,
        "curvature_clipped": False,
    }

    if (
        predictor in {"curvature", "quadratic", "sccv"}
        and len(history) >= 3
        and curvature_gain != 0.0
    ):
        _, c_prev, y_prev = _velocity_history_item(history[-3])
        previous_gap_coord = max(float(c0 - c_prev), 1e-8)
        previous_slope = (y0 - y_prev) / previous_gap_coord
        mean_gap = max(
            0.5 * (previous_gap_coord + source_gap_coord),
            1e-8,
        )
        second_derivative = (
            current_slope - previous_slope
        ) / mean_gap
        curvature_delta = (
            0.5
            * (target_gap_coord ** 2)
            * second_derivative
        )
        decay = 1.0 / (
            1.0
            + float(target_gap_steps)
            / max(curvature_decay, 1e-6)
        )
        curvature_delta = (
            curvature_delta * curvature_gain * decay
        )
        curvature_delta = _latent_feedback_low_frequency(
            curvature_delta,
            forecast_low_freq_ratio,
        )
        curvature_delta, curvature_rel, curvature_clipped = (
            _velocity_skip_clip_relative(
                curvature_delta,
                pred,
                max(curvature_clip_ratio, 0.0),
            )
        )
        pred = pred + curvature_delta.to(pred.dtype)
        info.update({
            "mode": "scheduler_normalized_sccv",
            "previous_gap_coord": float(previous_gap_coord),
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
            "last_actual_coord": None,
            "actual_steps": [],
            "actual_coords": [],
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



def _velocity_skip_calibrate(
    transformer,
    noise_pred: torch.Tensor,
    step: int,
    coord: Optional[float] = None,
) -> None:
    if not bool(getattr(transformer, "velocity_skip_enabled", False)):
        return

    state, trace = _velocity_skip_state(transformer)
    history = state.setdefault("history", [])
    trace_mode = str(
        getattr(transformer, "velocity_skip_trace_mode", "summary")
        or "summary"
    ).lower()
    full_trace = trace_mode == "full"
    base = noise_pred.detach().to(torch.float32)

    pred, info = _velocity_skip_predict_raw(
        history,
        step,
        coord=coord,
        **_velocity_skip_raw_kwargs(transformer),
    )
    if pred is not None:
        pred = pred.to(device=base.device, dtype=base.dtype)
        residual_raw = base - pred
        residual = _latent_feedback_low_frequency(
            residual_raw,
            float(
                getattr(
                    transformer,
                    "velocity_skip_low_freq_ratio",
                    1.0,
                )
            ),
        ).to(torch.float32)
        gain = max(
            float(
                getattr(
                    transformer,
                    "velocity_skip_residual_gain",
                    0.35,
                )
            ),
            1e-6,
        )
        clip_ratio = float(
            getattr(transformer, "velocity_skip_clip_ratio", 0.025)
            or 0.0
        )
        beta = float(
            getattr(transformer, "velocity_skip_residual_beta", 0.8)
        )
        min_alignment = float(
            getattr(transformer, "velocity_skip_min_alignment", -0.05)
        )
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
        state["last_residual_rel_l2"] = float(
            residual_info["rel_l2"]
        )
        state["last_stored_residual_rel_l2"] = float(
            residual_info["stored_rel_l2"]
        )
        state["last_residual_alignment"] = float(
            residual_info["alignment"]
        )

        detail_info = None
        if bool(
            getattr(
                transformer,
                "velocity_skip_detail_feedback",
                False,
            )
        ):
            detail = _latent_feedback_high_frequency(
                residual_raw,
                float(
                    getattr(
                        transformer,
                        "velocity_skip_detail_freq_ratio",
                        0.65,
                    )
                ),
            ).to(torch.float32)
            detail_info = _velocity_skip_update_ema(
                state,
                detail,
                base,
                "detail_ema",
                "detail_reliability",
                float(
                    getattr(
                        transformer,
                        "velocity_skip_detail_beta",
                        beta,
                    )
                ),
                max(
                    float(
                        getattr(
                            transformer,
                            "velocity_skip_detail_gain",
                            0.18,
                        )
                    ),
                    1e-6,
                ),
                float(
                    getattr(
                        transformer,
                        "velocity_skip_detail_clip_ratio",
                        0.006,
                    )
                    or 0.0
                ),
                float(
                    getattr(
                        transformer,
                        "velocity_skip_detail_min_alignment",
                        min_alignment,
                    )
                ),
            )

        state["calibrate_count"] = int(
            state.get("calibrate_count", 0)
        ) + 1
        if full_trace:
            trace.append({
                "step": int(step),
                "coord": None if coord is None else float(coord),
                "event": "calibrate",
                "mode": info.get("mode") if info else None,
                "k": info.get("k") if info else None,
                "source_gap_coord": (
                    info.get("source_gap_coord") if info else None
                ),
                "target_gap_coord": (
                    info.get("target_gap_coord") if info else None
                ),
                "residual_rel_l2": residual_info["rel_l2"],
                "stored_residual_rel_l2": residual_info[
                    "stored_rel_l2"
                ],
                "alignment": residual_info["alignment"],
                "reliability": float(
                    state.get("reliability", 0.0)
                ),
                "detail_rel_l2": (
                    detail_info["rel_l2"]
                    if detail_info is not None else None
                ),
                "detail_stored_rel_l2": (
                    detail_info["stored_rel_l2"]
                    if detail_info is not None else None
                ),
                "detail_alignment": (
                    detail_info["alignment"]
                    if detail_info is not None else None
                ),
                "detail_reliability": float(
                    state.get("detail_reliability", 0.0)
                ),
            })

    if coord is None:
        history.append((int(step), base.detach()))
    else:
        history.append((int(step), float(coord), base.detach()))

    max_history = max(
        2,
        int(getattr(transformer, "velocity_skip_history", 2)),
    )
    if len(history) > max_history:
        del history[:-max_history]

    state["last_actual_step"] = int(step)
    state["last_actual_coord"] = (
        None if coord is None else float(coord)
    )
    state.setdefault("actual_steps", []).append(int(step))
    if coord is not None:
        state.setdefault("actual_coords", []).append(float(coord))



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



def _velocity_skip_predict(
    transformer,
    step: int,
    dtype: torch.dtype,
    device: torch.device,
    coord: Optional[float] = None,
) -> torch.Tensor:
    state, trace = _velocity_skip_state(transformer)
    pred, info = _velocity_skip_predict_raw(
        state.get("history", []),
        step,
        coord=coord,
        **_velocity_skip_raw_kwargs(transformer),
    )
    if pred is None:
        raise RuntimeError(
            "velocity_skip requested before any actual velocity is available"
        )

    pred = pred.to(device=device, dtype=torch.float32)
    raw = pred
    ema = state.get("residual_ema")
    reliability = max(
        0.0,
        min(1.0, float(state.get("reliability", 0.0))),
    )
    gain_base = float(
        getattr(transformer, "velocity_skip_residual_gain", 0.35)
    )
    last_actual = state.get("last_actual_step")
    applied_gain = 0.0
    applied_detail_gain = 0.0
    residual_rel = 0.0
    detail_rel = 0.0
    clipped = False
    detail_clipped = False

    if ema is not None and reliability > 0.0 and last_actual is not None:
        gap = max(int(step) - int(last_actual), 0)
        decay = 1.0 / (
            1.0
            + float(gap)
            / max(
                float(getattr(transformer, "velocity_skip_decay", 8.0)),
                1e-6,
            )
        )
        applied_gain = gain_base * reliability * decay
        if applied_gain > 0.0:
            delta = ema.to(
                device=device,
                dtype=torch.float32,
            ) * float(applied_gain)
            delta, residual_rel, clipped = _velocity_skip_clip(
                delta,
                raw,
                float(
                    getattr(
                        transformer,
                        "velocity_skip_clip_ratio",
                        0.025,
                    )
                    or 0.0
                ),
            )
            pred = raw + delta.to(torch.float32)

    detail_ema = state.get("detail_ema")
    detail_reliability = max(
        0.0,
        min(
            1.0,
            float(state.get("detail_reliability", 0.0)),
        ),
    )
    if (
        bool(
            getattr(
                transformer,
                "velocity_skip_detail_feedback",
                False,
            )
        )
        and detail_ema is not None
        and detail_reliability > 0.0
        and last_actual is not None
    ):
        gap = max(int(step) - int(last_actual), 0)
        decay = 1.0 / (
            1.0
            + float(gap)
            / max(
                float(
                    getattr(
                        transformer,
                        "velocity_skip_detail_decay",
                        6.0,
                    )
                ),
                1e-6,
            )
        )
        applied_detail_gain = (
            float(
                getattr(
                    transformer,
                    "velocity_skip_detail_gain",
                    0.18,
                )
            )
            * detail_reliability
            * decay
        )
        if applied_detail_gain > 0.0:
            detail_delta = detail_ema.to(
                device=device,
                dtype=torch.float32,
            ) * float(applied_detail_gain)
            detail_delta, detail_rel, detail_clipped = (
                _velocity_skip_clip(
                    detail_delta,
                    pred,
                    float(
                        getattr(
                            transformer,
                            "velocity_skip_detail_clip_ratio",
                            0.006,
                        )
                        or 0.0
                    ),
                )
            )
            pred = pred + detail_delta.to(torch.float32)

    state["apply_count"] = int(state.get("apply_count", 0)) + 1
    state.setdefault("skipped_steps", []).append(int(step))
    trace_mode = str(
        getattr(transformer, "velocity_skip_trace_mode", "summary")
        or "summary"
    ).lower()
    if trace_mode == "full":
        trace.append({
            "step": int(step),
            "coord": None if coord is None else float(coord),
            "event": "skip",
            "mode": info.get("mode") if info else None,
            "k": info.get("k") if info else None,
            "source_gap_coord": (
                info.get("source_gap_coord") if info else None
            ),
            "target_gap_coord": (
                info.get("target_gap_coord") if info else None
            ),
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

# VELO_HY_RAVR_TRANSFER_20260824
# Architecture-invariant RAVR transfer for HunyuanVideo.
# The frozen Wan selector is evaluated in anchor-ordinal coordinates.
# Only the validated HTS expert is activated on Hunyuan; the Wan-specific
# MOTION expert is logged as a diagnostic and intentionally falls back to BASE.

def _velo_hy_ravr_enabled() -> bool:
    import os
    return os.environ.get("VELO_HY_RAVR_ENABLE", "0") == "1"


def _velo_hy_ravr_state(transformer):
    state = getattr(transformer, "_velo_hy_ravr_state", None)
    if state is None:
        state = {
            "last_actual_step": None,
            "old_g": None,
            "transition_count": 0,
            "route": "BASE",
            "route_locked": False,
            "motion_diag": False,
        }
        transformer._velo_hy_ravr_state = state
    return state


def _velo_hy_ravr_reset(transformer) -> None:
    if not _velo_hy_ravr_enabled():
        return

    # Capture the pre-output-head hidden state only on true transformer calls.
    # Replaying norm_out for HTS must not mutate this history.
    if getattr(transformer, "_velo_hy_ravr_hook_handle", None) is None:
        def _capture(_module, args):
            if not _velo_hy_ravr_enabled():
                return
            if getattr(transformer, "_velo_hy_ravr_head_replay", False):
                return
            if not args:
                return
            hidden = args[0]
            _prev = getattr(
                transformer, "_velo_hy_ravr_current_hidden", None
            )
            if _prev is not None:
                _prev = _prev.detach().to("cpu")
            transformer._velo_hy_ravr_prev_hidden = _prev
            transformer._velo_hy_ravr_current_hidden = hidden.detach()

        transformer._velo_hy_ravr_hook_handle = (
            transformer.norm_out.register_forward_pre_hook(_capture)
        )

    transformer._velo_hy_ravr_prev_hidden = None
    transformer._velo_hy_ravr_current_hidden = None
    transformer._velo_hy_ravr_state = {
        "last_actual_step": None,
        "old_g": None,
        "transition_count": 0,
        "route": "BASE",
        "route_locked": False,
        "motion_diag": False,
    }

    import os
    forced = os.environ.get("VELO_HY_RAVR_FORCE_ROUTE", "").strip().upper()
    if forced in {"BASE", "HTS"}:
        transformer._velo_hy_ravr_state["route"] = forced
        transformer._velo_hy_ravr_state["route_locked"] = True
        print(f"[HY_RAVR_ROUTE] forced=1 route={forced}")


def _velo_hy_ravr_head_transport(
    transformer,
    anchor_hidden: torch.Tensor,
    timestep: torch.Tensor,
    pooled_projections: torch.Tensor,
    guidance: torch.Tensor,
    target_shape,
) -> torch.Tensor:
    if anchor_hidden is None:
        raise RuntimeError("HY-RAVR head transport requested without anchor hidden state")

    target_shape = tuple(int(x) for x in target_shape)
    if len(target_shape) != 5:
        raise RuntimeError(f"HY-RAVR expected 5D target shape, got {target_shape}")

    hidden = anchor_hidden
    if hidden.device.type == "cpu":
        hidden = hidden.to(next(transformer.proj_out.parameters()).device)
    timestep = timestep.to(device=hidden.device)
    pooled_projections = pooled_projections.to(device=hidden.device)
    guidance = guidance.to(device=hidden.device)
    temb, _ = transformer.time_text_embed(
        timestep, pooled_projections, guidance
    )

    transformer._velo_hy_ravr_head_replay = True
    try:
        out = transformer.norm_out(hidden, temb)
        out = transformer.proj_out(out)
    finally:
        transformer._velo_hy_ravr_head_replay = False

    batch, _channels, frames, height, width = target_shape
    p = int(transformer.config.patch_size)
    p_t = int(transformer.config.patch_size_t)
    post_f = frames // p_t
    post_h = height // p
    post_w = width // p

    out = out.reshape(
        batch, post_f, post_h, post_w, -1, p_t, p, p
    )
    out = out.permute(0, 4, 1, 5, 2, 6, 3, 7)
    out = out.flatten(6, 7).flatten(4, 5).flatten(2, 3)
    if tuple(out.shape) != target_shape:
        raise RuntimeError(
            f"HY-RAVR head output shape mismatch: {tuple(out.shape)} != {target_shape}"
        )
    return out


def _velo_hy_ravr_choose_route(transformer) -> None:
    state = _velo_hy_ravr_state(transformer)
    if state.get("route_locked", False):
        return
    if int(state.get("transition_count", 0)) < 5:
        return

    tau3 = state.get("tau3")
    tau4 = state.get("tau4")
    tau5 = state.get("tau5")
    res4 = state.get("res4")
    res5 = state.get("res5")
    if None in (tau3, tau4, tau5, res4, res5):
        state["route"] = "BASE"
        state["route_locked"] = True
        print("[HY_RAVR_ROUTE] route=BASE reason=incomplete_diagnostics")
        return

    # Frozen Wan Narrow-RAVR thresholds, transferred by real-anchor ordinal:
    # Hunyuan startup actual anchors are [0,1,2,3,4,6], so tau5 is measured
    # at step 6. Gap normalization in the tangent diagnostic handles 4->6.
    if float(tau4) > 0.25:
        route = "HTS"
        motion_diag = False
    else:
        motion_diag = (
            -0.20 < float(tau4) < -0.05
            and float(res4) > 0.14
            and (
                float(tau5) > 0.10
                or (
                    float(tau3) < -0.30
                    and float(tau5) < -0.15
                    and float(res5) < 0.15
                )
            )
        )
        # The Wan MOTION expert changes its anchor schedule/TMR and is not
        # architecture-invariant. Do not invent a Hunyuan expert here.
        route = "BASE"

    state["route"] = route
    state["motion_diag"] = bool(motion_diag)
    state["route_locked"] = True
    print(
        "[HY_RAVR_ROUTE] "
        f"route={route} motion_diag={int(bool(motion_diag))} "
        f"tau3={float(tau3):+.6f} tau4={float(tau4):+.6f} "
        f"tau5={float(tau5):+.6f} res4={float(res4):.6f} "
        f"res5={float(res5):.6f}"
    )


def _velo_hy_ravr_observe_actual(
    transformer,
    actual_velocity: torch.Tensor,
    step: int,
    timestep: torch.Tensor,
    pooled_projections: torch.Tensor,
    guidance: torch.Tensor,
) -> None:
    if not _velo_hy_ravr_enabled():
        return

    state = _velo_hy_ravr_state(transformer)
    if state.get("route_locked", False):
        return

    prev_hidden = getattr(transformer, "_velo_hy_ravr_prev_hidden", None)
    last_step = state.get("last_actual_step")
    if prev_hidden is None or last_step is None:
        state["last_actual_step"] = int(step)
        return

    ref = _velo_hy_ravr_head_transport(
        transformer,
        prev_hidden,
        timestep,
        pooled_projections,
        guidance,
        actual_velocity.shape,
    )
    actual32 = actual_velocity.detach().to(torch.float32)
    residual = actual32 - ref.detach().to(torch.float32)
    denom = actual32.norm().clamp_min(1e-6)
    res_rel = float((residual.norm() / denom).detach().cpu())

    gap = max(int(step) - int(last_step), 1)
    old_g = state.get("old_g")
    tau = None
    if old_g is not None:
        pred_residual = old_g.to(
            device=residual.device, dtype=torch.float32
        ) * float(gap)
        pred_flat = pred_residual.reshape(-1)
        residual_flat = residual.reshape(-1)
        tau_t = torch.dot(residual_flat, pred_flat) / (
            torch.dot(pred_flat, pred_flat).clamp_min(1e-12)
        )
        tau = float(tau_t.detach().cpu())

    state["old_g"] = (residual / float(gap)).detach()
    state["last_actual_step"] = int(step)
    state["transition_count"] = int(state.get("transition_count", 0)) + 1
    k = int(state["transition_count"])
    if tau is not None:
        state[f"tau{k}"] = float(tau)
    state[f"res{k}"] = float(res_rel)

    if k <= 5:
        print(
            "[HY_RAVR_DIAG] "
            f"step={int(step)} ordinal={k} gap={gap} "
            f"tau={('nan' if tau is None else f'{tau:+.6f}')} "
            f"res={res_rel:.6f}"
        )
    _velo_hy_ravr_choose_route(transformer)


def _velo_hy_ravr_apply_skip(
    transformer,
    pred_velocity: torch.Tensor,
    timestep: torch.Tensor,
    pooled_projections: torch.Tensor,
    guidance: torch.Tensor,
) -> torch.Tensor:
    if not _velo_hy_ravr_enabled():
        return pred_velocity
    state = _velo_hy_ravr_state(transformer)
    if state.get("route") != "HTS":
        return pred_velocity

    anchor_hidden = getattr(transformer, "_velo_hy_ravr_current_hidden", None)
    if anchor_hidden is None:
        return pred_velocity

    ref = _velo_hy_ravr_head_transport(
        transformer,
        anchor_hidden,
        timestep,
        pooled_projections,
        guidance,
        pred_velocity.shape,
    )
    import os
    kappa = float(os.environ.get("VELO_HY_RAVR_HTS_KAPPA", "0.15"))
    kappa = min(max(kappa, 0.0), 1.0)
    pred32 = pred_velocity.to(torch.float32)
    ref32 = ref.to(device=pred_velocity.device, dtype=torch.float32)
    corrected = ref32 + kappa * (pred32 - ref32)
    state["hts_apply_count"] = int(state.get("hts_apply_count", 0)) + 1
    return corrected.to(dtype=pred_velocity.dtype)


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
            1`. Higher guidance scale encourages to generate images that are closely linked to the text`prompt`,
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
            weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt`input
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
            The list of tensor inputs for the `callback_on_step_end` function. The tensors specified inthe list
            will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
            `._callback_tensor_inputs` attribute of your pipeline class.

    Examples:

    Returns:
        [`~HunyuanVideoPipelineOutput`] or `tuple`:
            If `return_dict` is `True`, [`HunyuanVideoPipelineOutput`] is returned, otherwise a `tuple`is returned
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

    # VELO_STATECONS_RESET_20260819
    # Reset per generated sample/prompt. History stores x0 estimates only
    # at real denoiser anchors.
    if __import__("os").environ.get("VELO_STATECONS_ENABLE", "0") == "1":
        self.transformer._velo_statecons_x0_history = []

    velocity_scheduler_coords = None
    resolved_velocity_steps = None
    velocity_time_mode = str(
        getattr(
            self.transformer,
            "velocity_skip_time_parameterization",
            "step",
        )
        or "step"
    ).lower()
    if (
        bool(
            getattr(
                self.transformer,
                "velocity_skip_enabled",
                False,
            )
        )
        and velocity_time_mode == "scheduler"
    ):
        (
            velocity_scheduler_coords,
            resolved_velocity_steps,
            velocity_scheduler_source,
        ) = prepare_velocity_schedule(
            self.transformer,
            self.scheduler,
            timesteps,
        )
        print(
            "[VeloForesight:Hunyuan] "
            f"time=scheduler/{velocity_scheduler_source}; "
            f"anchors={resolved_velocity_steps}"
        )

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
    if _velo_hy_ravr_enabled():
        _velo_hy_ravr_reset(self.transformer)


    # VELO_HY_RAVR_EMPTY_CACHE_20260824
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 7. Denoising loop
    num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
    self._num_timesteps = len(timesteps)

    with self.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            if self.interrupt:
                continue

            self._current_timestep = t

            velocity_coord = (
                float(velocity_scheduler_coords[i])
                if velocity_scheduler_coords is not None
                else None
            )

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
                    self.transformer,
                    int(i),
                    transformer_dtype,
                    latents.device,
                    coord=velocity_coord,
                )
                if _velo_hy_ravr_enabled():
                    _hy_ravr_timestep = t.expand(latents.shape[0]).to(latents.dtype)
                    noise_pred = _velo_hy_ravr_apply_skip(
                        self.transformer,
                        noise_pred,
                        _hy_ravr_timestep,
                        pooled_prompt_embeds,
                        guidance,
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

                
                if _velo_hy_ravr_enabled():
                    _hy_ravr_timestep = t.expand(latents.shape[0]).to(latents.dtype)
                    _velo_hy_ravr_observe_actual(
                        self.transformer,
                        noise_pred,
                        int(i),
                        _hy_ravr_timestep,
                        pooled_prompt_embeds,
                        guidance,
                    )

                noise_pred = _latent_feedback_apply(self.transformer, noise_pred, int(i), True)
                if velocity_skip_enabled:
                    _velocity_skip_calibrate(
                        self.transformer,
                        noise_pred,
                        int(i),
                        coord=velocity_coord,
                    )


            # VELO_STATECONS_CGA_20260820
            _cga_base_velocity = None
            if (
                velocity_do_skip
                and __import__('os').environ.get(
                    'VELO_STATECONS_CGA_ENABLE','0'
                ) == '1'
            ):
                _cga_base_velocity = (
                    noise_pred.detach().to(torch.float32)
                )
            # VELO_STATECONS_CORRECTION_20260819
            #
            # Closed-loop state-consistent velocity forecasting.
            #
            # FlowMatch relation:
            #   x0_hat = x_t - sigma_t * v_hat
            #
            # At REAL anchors we store the model-implied x0 estimate.
            # At SKIPPED steps we derive a velocity that is consistent
            # with the recent real-anchor x0 trajectory, then add only
            # a small, norm-clipped correction to SCCV.
            #
            # No additional transformer/DiT forward is introduced.

            _sc_env = __import__("os").environ
            _sc_enabled = (
                _sc_env.get("VELO_STATECONS_ENABLE", "0") == "1"
            )

            if _sc_enabled and velocity_skip_enabled:
                _sc_strength = float(
                    _sc_env.get("VELO_STATECONS_STRENGTH", "0.15")
                )
                _sc_clip_ratio = float(
                    _sc_env.get("VELO_STATECONS_CLIP", "0.05")
                )
                _sc_mode = str(
                    _sc_env.get("VELO_STATECONS_MODE", "hold")
                ).lower()

                # Use the scheduler's ACTUAL internal sigma rather than
                # assuming the input np.linspace values remain unchanged.
                _sc_sigma_idx = int(
                    self.scheduler.index_for_timestep(t)
                )
                _sc_sigma = float(
                    self.scheduler.sigmas[_sc_sigma_idx]
                    .detach()
                    .float()
                    .cpu()
                    .item()
                )

                _sc_actual_raw = getattr(
                    self.transformer,
                    "velocity_skip_actual_steps",
                    None,
                )

                if _sc_actual_raw is None:
                    _sc_is_anchor = True
                else:
                    _sc_anchor_set = {
                        int(x)
                        for x in list(_sc_actual_raw)
                    }
                    _sc_is_anchor = int(i) in _sc_anchor_set

                _sc_hist = getattr(
                    self.transformer,
                    "_velo_statecons_x0_history",
                    [],
                )

                if _sc_is_anchor:
                    # Real model output => trustworthy x0 state checkpoint.
                    _sc_x0 = (
                        latents.to(torch.float32)
                        - _sc_sigma
                        * noise_pred.to(torch.float32)
                    ).detach()

                    _sc_hist.append(
                        (
                            int(i),
                            float(_sc_sigma),
                            _sc_x0,
                        )
                    )

                    # Only two real checkpoints are needed.
                    self.transformer._velo_statecons_x0_history = (
                        _sc_hist[-2:]
                    )

                elif len(_sc_hist) >= 1 and _sc_sigma > 1e-5:
                    _, _sc_s1, _sc_x01 = _sc_hist[-1]

                    # --------------------------------------------------
                    # Target clean-state trajectory.
                    # --------------------------------------------------
                    if _sc_mode == "linear" and len(_sc_hist) >= 2:
                        _, _sc_s0, _sc_x00 = _sc_hist[-2]

                        _sc_ds = float(_sc_s1 - _sc_s0)

                        if abs(_sc_ds) > 1e-8:
                            _sc_alpha = (
                                float(_sc_sigma - _sc_s1)
                                / _sc_ds
                            )

                            _sc_x0_target = (
                                _sc_x01
                                + _sc_alpha
                                * (_sc_x01 - _sc_x00)
                            )
                        else:
                            _sc_x0_target = _sc_x01
                    else:
                        _sc_x0_target = _sc_x01

                    # Velocity implied by current latent and target x0.
                    _sc_v_state = (
                        latents.to(torch.float32)
                        - _sc_x0_target
                    ) / max(float(_sc_sigma), 1e-5)

                    _sc_pred = noise_pred.to(torch.float32)

                    # Scheduler-aware strength:
                    # weak in noisy early steps, stronger near the end.
                    _sc_eff = (
                        _sc_strength
                        * max(
                            0.0,
                            min(
                                1.0,
                                1.0 - float(_sc_sigma),
                            ),
                        )
                    )

                    _sc_corr = (
                        _sc_eff
                        * (_sc_v_state - _sc_pred)
                    )

                    # --------------------------------------------------
                    # Relative global norm clipping.
                    # Prevent stale x0 estimates from making a large jump.
                    # --------------------------------------------------
                    _sc_ref_flat = _sc_pred.flatten(1)
                    _sc_corr_flat = _sc_corr.flatten(1)

                    _sc_ref_norm = torch.linalg.vector_norm(
                        _sc_ref_flat,
                        dim=1,
                    ).clamp_min(1e-8)

                    _sc_corr_norm = torch.linalg.vector_norm(
                        _sc_corr_flat,
                        dim=1,
                    ).clamp_min(1e-8)

                    _sc_max_norm = (
                        _sc_clip_ratio
                        * _sc_ref_norm
                    )

                    _sc_scale = torch.minimum(
                        torch.ones_like(_sc_corr_norm),
                        _sc_max_norm / _sc_corr_norm,
                    )

                    while _sc_scale.ndim < _sc_corr.ndim:
                        _sc_scale = _sc_scale.unsqueeze(-1)

                    _sc_corr = (
                        _sc_corr
                        * _sc_scale
                    )

                    # VELO_STATECONS_FRESH64_VARIANTS_20260819
                    _sc_variant = str(
                        _sc_env.get(
                            "VELO_STATECONS_VARIANT",
                            "v1",
                        )
                    ).lower()

                    # --------------------------------------------------
                    # Orthogonal StateCons:
                    # change velocity direction without directly
                    # modifying its component along SCCV prediction.
                    # --------------------------------------------------
                    if "orth" in _sc_variant:
                        _sc_p = _sc_pred.flatten(1)
                        _sc_c = _sc_corr.flatten(1)

                        _sc_den = (
                            (_sc_p * _sc_p)
                            .sum(dim=1)
                            .clamp_min(1e-8)
                        )

                        _sc_coeff = (
                            (_sc_c * _sc_p)
                            .sum(dim=1)
                            / _sc_den
                        )

                        while _sc_coeff.ndim < _sc_corr.ndim:
                            _sc_coeff = _sc_coeff.unsqueeze(-1)

                        _sc_corr = (
                            _sc_corr
                            - _sc_coeff * _sc_pred
                        )

                        # Re-apply original 5% correction safety bound.
                        _sc_corr_norm2 = (
                            torch.linalg.vector_norm(
                                _sc_corr.flatten(1),
                                dim=1,
                            )
                            .clamp_min(1e-8)
                        )

                        _sc_max2 = (
                            _sc_clip_ratio
                            * _sc_ref_norm
                        )

                        _sc_scale2 = torch.minimum(
                            torch.ones_like(_sc_corr_norm2),
                            _sc_max2 / _sc_corr_norm2,
                        )

                        while _sc_scale2.ndim < _sc_corr.ndim:
                            _sc_scale2 = _sc_scale2.unsqueeze(-1)

                        _sc_corr = (
                            _sc_corr
                            * _sc_scale2
                        )

                    _sc_candidate = (
                        _sc_pred + _sc_corr
                    )

                    # --------------------------------------------------
                    # Norm-preserving StateCons:
                    # retain SCCV velocity magnitude.
                    # --------------------------------------------------
                    if "norm" in _sc_variant:
                        _sc_candidate_norm = (
                            torch.linalg.vector_norm(
                                _sc_candidate.flatten(1),
                                dim=1,
                            )
                            .clamp_min(1e-8)
                        )

                        _sc_norm_scale = (
                            _sc_ref_norm
                            / _sc_candidate_norm
                        )

                        while (
                            _sc_norm_scale.ndim
                            < _sc_candidate.ndim
                        ):
                            _sc_norm_scale = (
                                _sc_norm_scale.unsqueeze(-1)
                            )

                        _sc_candidate = (
                            _sc_candidate
                            * _sc_norm_scale
                        )

                    # VELO_MP_STATECONS_20260819
                    # --------------------------------------------------
                    # Motion-Preserving StateCons.
                    #
                    # This block acts AFTER ordinary StateCons /
                    # orth_norm geometry and BEFORE the sampler receives
                    # the predicted velocity.
                    #
                    # Three independent mechanisms:
                    #
                    # (1) Temporal-residual restoration:
                    #     blend SCCV temporal residual back in.
                    #
                    # (2) No-motion-collapse projection:
                    #     candidate temporal-difference norm cannot fall
                    #     below a chosen fraction of SCCV's.
                    #
                    # (3) Motion-selective trust:
                    #     shrink StateCons correction at latent locations
                    #     with large temporal variation.
                    # --------------------------------------------------

                    _mp_restore = float(
                        _sc_env.get(
                            "VELO_MP_RESTORE_BETA",
                            "0.0",
                        )
                    )

                    _mp_floor = float(
                        _sc_env.get(
                            "VELO_MP_DIFF_FLOOR",
                            "0.0",
                        )
                    )

                    _mp_mask_strength = float(
                        _sc_env.get(
                            "VELO_MP_MASK_STRENGTH",
                            "0.0",
                        )
                    )

                    _mp_mask_tau = float(
                        _sc_env.get(
                            "VELO_MP_MASK_TAU",
                            "1.0",
                        )
                    )

                    _mp_renorm = (
                        str(
                            _sc_env.get(
                                "VELO_MP_RENORM",
                                "1",
                            )
                        ).lower()
                        not in {
                            "0",
                            "false",
                            "no",
                            "off",
                        }
                    )

                    _mp_active = (
                        _mp_restore > 0.0
                        or _mp_floor > 0.0
                        or _mp_mask_strength > 0.0
                    )

                    if (
                        _mp_active
                        and _sc_candidate.ndim == 5
                        and _sc_candidate.shape[2] > 1
                    ):

                        _mp_pred = _sc_pred.to(torch.float32)
                        _mp_cand = _sc_candidate.to(torch.float32)

                        # ----------------------------------------------
                        # A. Motion-selective StateCons trust.
                        #
                        # Motion proxy:
                        # RMS velocity difference between neighboring
                        # latent video frames.
                        #
                        # High-motion regions retain more of the raw
                        # SCCV prediction.
                        # ----------------------------------------------
                        if _mp_mask_strength > 0.0:

                            _mp_delta = (
                                _mp_cand
                                - _mp_pred
                            )

                            _mp_fd = (
                                _mp_pred[:, :, 1:]
                                - _mp_pred[:, :, :-1]
                            )

                            _mp_m = torch.sqrt(
                                torch.mean(
                                    _mp_fd * _mp_fd,
                                    dim=1,
                                    keepdim=True,
                                )
                                + 1e-12
                            )

                            _mp_motion = torch.zeros(
                                (
                                    _mp_pred.shape[0],
                                    1,
                                    _mp_pred.shape[2],
                                    _mp_pred.shape[3],
                                    _mp_pred.shape[4],
                                ),
                                device=_mp_pred.device,
                                dtype=_mp_pred.dtype,
                            )

                            _mp_count = torch.zeros_like(
                                _mp_motion
                            )

                            _mp_motion[:, :, 1:] += _mp_m
                            _mp_motion[:, :, :-1] += _mp_m

                            _mp_count[:, :, 1:] += 1.0
                            _mp_count[:, :, :-1] += 1.0

                            _mp_motion = (
                                _mp_motion
                                / _mp_count.clamp_min(1.0)
                            )

                            _mp_base = (
                                _mp_motion.mean(
                                    dim=(2, 3, 4),
                                    keepdim=True,
                                )
                                .clamp_min(1e-8)
                            )

                            _mp_mask = (
                                _mp_motion
                                / (
                                    _mp_motion
                                    + _mp_mask_tau
                                    * _mp_base
                                )
                            )

                            _mp_trust = (
                                1.0
                                - _mp_mask_strength
                                * _mp_mask
                            ).clamp(0.0, 1.0)

                            _mp_cand = (
                                _mp_pred
                                + _mp_delta
                                * _mp_trust
                            )

                        # ----------------------------------------------
                        # B. Restore SCCV temporal residual.
                        #
                        # beta=0 : unchanged candidate
                        # beta=1 : StateCons only changes the
                        #          temporal mean; all temporal residual
                        #          comes from SCCV.
                        # ----------------------------------------------
                        if _mp_restore > 0.0:

                            _mp_beta = max(
                                0.0,
                                min(
                                    1.0,
                                    _mp_restore,
                                ),
                            )

                            _mp_pm = _mp_pred.mean(
                                dim=2,
                                keepdim=True,
                            )

                            _mp_qm = _mp_cand.mean(
                                dim=2,
                                keepdim=True,
                            )

                            _mp_pr = (
                                _mp_pred - _mp_pm
                            )

                            _mp_qr = (
                                _mp_cand - _mp_qm
                            )

                            _mp_cand = (
                                _mp_qm
                                + (1.0 - _mp_beta)
                                * _mp_qr
                                + _mp_beta
                                * _mp_pr
                            )

                        # ----------------------------------------------
                        # C. No-Motion-Collapse projection.
                        #
                        # Neighbor-frame velocity difference is used
                        # as a temporal-motion-energy proxy.
                        #
                        # Only increases candidate temporal residual
                        # if StateCons has reduced it below the floor.
                        # ----------------------------------------------
                        if _mp_floor > 0.0:

                            _mp_pd = (
                                _mp_pred[:, :, 1:]
                                - _mp_pred[:, :, :-1]
                            )

                            _mp_qd = (
                                _mp_cand[:, :, 1:]
                                - _mp_cand[:, :, :-1]
                            )

                            _mp_pdn = (
                                torch.linalg.vector_norm(
                                    _mp_pd.flatten(1),
                                    dim=1,
                                )
                                .clamp_min(1e-8)
                            )

                            _mp_qdn = (
                                torch.linalg.vector_norm(
                                    _mp_qd.flatten(1),
                                    dim=1,
                                )
                                .clamp_min(1e-8)
                            )

                            _mp_target = (
                                _mp_floor
                                * _mp_pdn
                            )

                            _mp_scale = torch.maximum(
                                torch.ones_like(
                                    _mp_qdn
                                ),
                                _mp_target
                                / _mp_qdn,
                            )

                            _mp_qm = _mp_cand.mean(
                                dim=2,
                                keepdim=True,
                            )

                            _mp_qr = (
                                _mp_cand
                                - _mp_qm
                            )

                            while (
                                _mp_scale.ndim
                                < _mp_qr.ndim
                            ):
                                _mp_scale = (
                                    _mp_scale.unsqueeze(-1)
                                )

                            _mp_cand = (
                                _mp_qm
                                + _mp_qr
                                * _mp_scale
                            )

                        # ----------------------------------------------
                        # Preserve the SCCV velocity magnitude after
                        # temporal post-processing.
                        # ----------------------------------------------
                        if _mp_renorm:

                            _mp_cn = (
                                torch.linalg.vector_norm(
                                    _mp_cand.flatten(1),
                                    dim=1,
                                )
                                .clamp_min(1e-8)
                            )

                            _mp_sn = (
                                _sc_ref_norm
                                / _mp_cn
                            )

                            while (
                                _mp_sn.ndim
                                < _mp_cand.ndim
                            ):
                                _mp_sn = (
                                    _mp_sn.unsqueeze(-1)
                                )

                            _mp_cand = (
                                _mp_cand
                                * _mp_sn
                            )

                        _sc_candidate = _mp_cand

                    noise_pred = (
                        _sc_candidate
                    ).to(noise_pred.dtype)

                    # Lightweight trace for verifying that the mechanism
                    # is actually active.
                    if _sc_env.get(
                        "VELO_STATECONS_TRACE",
                        "0",
                    ) == "1":
                        _sc_final_rel = float(
                            torch.linalg.vector_norm(
                                _sc_corr.flatten(1),
                                dim=1,
                            ).mean()
                            /
                            torch.linalg.vector_norm(
                                _sc_pred.flatten(1),
                                dim=1,
                            ).clamp_min(1e-8).mean()
                        )

                        print(
                            "[STATECONS]"
                            f" step={int(i)}"
                            f" sigma={_sc_sigma:.5f}"
                            f" mode={_sc_mode}"
                            f" strength={_sc_strength:.3f}"
                            f" eff={_sc_eff:.3f}"
                            f" corr_rel={_sc_final_rel:.5f}"
                        )

            # VELO_CGA_FINAL_PRE_SCHEDULER_20260821
            #
            # IMPORTANT:
            # This must be AFTER every StateCons/variant assignment
            # and immediately BEFORE scheduler.step().
            #
            if _cga_base_velocity is not None:
                _cga_env = __import__("os").environ

                _cga_after = noise_pred.to(torch.float32)

                _cga_base = _cga_base_velocity.to(
                    device=_cga_after.device,
                    dtype=torch.float32,
                )

                # final StateCons correction relative to raw SCCV
                _cga_delta = _cga_after - _cga_base

                _cga_base_norm = (
                    torch.linalg.vector_norm(
                        _cga_base.flatten(1),
                        dim=1,
                    )
                    .clamp_min(1e-8)
                    .mean()
                )

                _cga_delta_norm = (
                    torch.linalg.vector_norm(
                        _cga_delta.flatten(1),
                        dim=1,
                    )
                    .mean()
                )

                _cga_rel = float(
                    (_cga_delta_norm / _cga_base_norm)
                    .detach()
                    .float()
                    .cpu()
                )

                _cga_clip = float(
                    _cga_env.get(
                        "VELO_STATECONS_CLIP",
                        "0.05",
                    )
                )

                _cga_rel_frac = min(
                    max(
                        _cga_rel
                        / max(_cga_clip, 1e-8),
                        0.0,
                    ),
                    1.0,
                )

                # actual DiT-forward anchors
                _cga_steps = sorted(
                    int(x)
                    for x in (
                        getattr(
                            self.transformer,
                            "velocity_skip_actual_steps",
                            None,
                        )
                        or []
                    )
                )

                _cga_prev = [
                    x for x in _cga_steps
                    if x < int(i)
                ]

                _cga_next = [
                    x for x in _cga_steps
                    if x > int(i)
                ]

                if _cga_prev:
                    _cga_p = _cga_prev[-1]
                    _cga_gap = int(i) - _cga_p
                else:
                    _cga_p = int(i)
                    _cga_gap = 0

                if _cga_next:
                    _cga_n = _cga_next[0]

                    _cga_interval = max(
                        _cga_n - _cga_p,
                        1,
                    )

                    _cga_phase = min(
                        max(
                            float(_cga_gap)
                            / float(_cga_interval),
                            0.0,
                        ),
                        1.0,
                    )
                else:
                    _cga_phase = min(
                        float(_cga_gap) / 4.0,
                        1.0,
                    )

                _cga_boost = float(
                    _cga_env.get(
                        "VELO_CGA_BOOST",
                        "0.25",
                    )
                )

                _cga_drop = float(
                    _cga_env.get(
                        "VELO_CGA_DROP",
                        "0.25",
                    )
                )

                _cga_min = float(
                    _cga_env.get(
                        "VELO_CGA_MIN_GAIN",
                        "0.75",
                    )
                )

                _cga_max = float(
                    _cga_env.get(
                        "VELO_CGA_MAX_GAIN",
                        "1.25",
                    )
                )

                # small correction => higher confidence
                _cga_conf = 1.0 - _cga_rel_frac

                # large correction deep into long gap => risky
                _cga_risk = (
                    _cga_phase
                    * _cga_rel_frac
                )

                _cga_gain = (
                    1.0
                    + _cga_boost * _cga_conf
                    - _cga_drop * _cga_risk
                )

                _cga_gain = min(
                    max(
                        _cga_gain,
                        _cga_min,
                    ),
                    _cga_max,
                )

                _cga_delta = (
                    _cga_delta
                    * _cga_gain
                )

                # final safety bound relative to SCCV
                _cga_max_rel = float(
                    _cga_env.get(
                        "VELO_CGA_MAX_REL",
                        "0.06",
                    )
                )

                _cga_new_norm = (
                    torch.linalg.vector_norm(
                        _cga_delta.flatten(1),
                        dim=1,
                    )
                    .mean()
                )

                _cga_new_rel = (
                    _cga_new_norm
                    / _cga_base_norm
                )

                if (
                    float(
                        _cga_new_rel
                        .detach()
                        .float()
                        .cpu()
                    )
                    > _cga_max_rel
                ):
                    _cga_delta = (
                        _cga_delta
                        * (
                            _cga_max_rel
                            / _cga_new_rel.clamp_min(1e-8)
                        )
                    )

                noise_pred = (
                    _cga_base
                    + _cga_delta
                ).to(
                    dtype=noise_pred.dtype
                )

                if (
                    _cga_env.get(
                        "VELO_CGA_TRACE",
                        "0",
                    )
                    == "1"
                ):
                    print(
                        "[CGA]"
                        f" step={int(i)}"
                        f" rel={_cga_rel:.6f}"
                        f" phase={_cga_phase:.3f}"
                        f" gain={_cga_gain:.4f}"
                    )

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
