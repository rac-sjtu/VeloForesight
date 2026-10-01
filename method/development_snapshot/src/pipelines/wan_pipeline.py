from typing import Callable, List, Optional, Union

import torch

from diffusers.pipelines.wan.pipeline_wan import *

def _missing_optional_utils_helper(name: str):
    def _missing(*args, **kwargs):
        raise RuntimeError(
            f"Optional Wan feature helper '{name}' is unavailable in the "
            "current Spectrum utils implementation. Disable guidance/feature "
            "anchor experiments or install their full utils implementation."
        )
    return _missing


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
from pipelines.velocity_schedule import prepare_velocity_schedule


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



def _velocity_history_item(item):
    """Read both legacy (step, tensor) and normalized (step, coord, tensor) history."""
    if len(item) == 3:
        step, coord, value = item
        return int(step), float(coord), value
    if len(item) == 2:
        step, value = item
        return int(step), float(step), value
    raise ValueError(f"Unsupported velocity history item: {type(item)} / len={len(item)}")



# VELO_HTS_PIPELINE_20260823
def _velo_hts_head_transport_one(
    transformer,
    anchor_hidden: torch.Tensor,
    timestep: torch.Tensor,
    latent_shape,
) -> torch.Tensor:
    """Apply Wan's CURRENT timestep output head to a cached REAL feature."""

    if anchor_hidden is None:
        raise RuntimeError("HTS missing real hidden anchor.")

    if anchor_hidden.ndim != 3:
        raise RuntimeError(
            f"HTS expected [B,N,D] anchor, got {tuple(anchor_hidden.shape)}"
        )

    ce = transformer.condition_embedder

    # Reproduce ONLY the timestep branch of WanTimeTextImageEmbedding.
    # Avoid recomputing text projection because output head uses only temb.
    ts = ce.timesteps_proj(timestep)

    time_param = next(iter(ce.time_embedder.parameters()))

    if ts.device != time_param.device:
        ts = ts.to(time_param.device)

    if (
        ts.dtype != time_param.dtype
        and time_param.dtype != torch.int8
    ):
        ts = ts.to(time_param.dtype)

    temb = ce.time_embedder(ts)

    # Native Wan head uses temb in transformer hidden dtype.
    temb = temb.to(dtype=anchor_hidden.dtype)

    table = transformer.scale_shift_table
    if temb.device != table.device:
        temb = temb.to(table.device)

    shift, scale = (
        table + temb.unsqueeze(1)
    ).chunk(2, dim=1)

    shift = shift.to(anchor_hidden.device)
    scale = scale.to(anchor_hidden.device)

    h = (
        transformer.norm_out(anchor_hidden.float())
        * (1.0 + scale)
        + shift
    ).type_as(anchor_hidden)

    h = transformer.proj_out(h)

    B, C, F, H, W = [int(x) for x in latent_shape]
    p_t, p_h, p_w = transformer.config.patch_size

    post_f = F // int(p_t)
    post_h = H // int(p_h)
    post_w = W // int(p_w)

    expected_tokens = post_f * post_h * post_w

    if int(anchor_hidden.shape[0]) != B:
        raise RuntimeError(
            "HTS batch mismatch: "
            f"anchor={anchor_hidden.shape[0]} latent={B}"
        )

    if int(anchor_hidden.shape[1]) != expected_tokens:
        raise RuntimeError(
            "HTS token mismatch: "
            f"anchor={anchor_hidden.shape[1]} "
            f"expected={expected_tokens}"
        )

    h = h.reshape(
        B,
        post_f,
        post_h,
        post_w,
        int(p_t),
        int(p_h),
        int(p_w),
        -1,
    )

    h = h.permute(0, 7, 1, 4, 2, 5, 3, 6)

    out = (
        h.flatten(6, 7)
        .flatten(4, 5)
        .flatten(2, 3)
    )

    if tuple(out.shape) != (B, C, F, H, W):
        raise RuntimeError(
            "HTS output shape mismatch: "
            f"got={tuple(out.shape)} "
            f"expected={(B,C,F,H,W)}"
        )

    return out


def _velo_hts_apply(
    transformer,
    sccv_pred: torch.Tensor,
    step: int,
    timestep: torch.Tensor,
    latents: torch.Tensor,
    guidance_scale: float,
    do_cfg: bool,
) -> torch.Tensor:
    """Shrink SCCV toward CURRENT-head(last-real-feature)."""

    env = __import__("os").environ

    enabled = env.get("VELO_HTS_ENABLE", "0") == "1"
    trace = env.get("VELO_HTS_TRACE", "0") == "1"

    if not enabled and not trace:
        return sccv_pred

    cond_h = getattr(
        transformer,
        "_velo_hts_anchor_hidden_cond",
        None,
    )
    cond_step = getattr(
        transformer,
        "_velo_hts_anchor_step_cond",
        None,
    )

    if cond_h is None or cond_step is None:
        if enabled:
            raise RuntimeError(
                f"HTS enabled at step={step} without cond anchor."
            )
        return sccv_pred

    cond_ref = _velo_hts_head_transport_one(
        transformer,
        cond_h,
        timestep,
        tuple(latents.shape),
    )

    anchor_step = int(cond_step)

    if do_cfg:
        uncond_h = getattr(
            transformer,
            "_velo_hts_anchor_hidden_uncond",
            None,
        )
        uncond_step = getattr(
            transformer,
            "_velo_hts_anchor_step_uncond",
            None,
        )

        if uncond_h is None or uncond_step is None:
            raise RuntimeError(
                f"HTS CFG missing uncond anchor at step={step}."
            )

        if int(uncond_step) != anchor_step:
            raise RuntimeError(
                "HTS cond/uncond anchor desync: "
                f"{anchor_step} vs {int(uncond_step)}"
            )

        uncond_ref = _velo_hts_head_transport_one(
            transformer,
            uncond_h,
            timestep,
            tuple(latents.shape),
        )

        ref = (
            uncond_ref.float()
            + float(guidance_scale)
            * (
                cond_ref.float()
                - uncond_ref.float()
            )
        )
    else:
        ref = cond_ref.float()

    pred32 = sccv_pred.float()

    h = max(int(step) - anchor_step, 1)

    a = max(
        0.0,
        float(env.get("VELO_HTS_A", "0.0")),
    )

    kappa = __import__("math").exp(
        -a * max(float(h) - 1.0, 0.0)
    )

    if enabled:
        out = ref + kappa * (pred32 - ref)
    else:
        out = pred32

    if trace:
        eps = 1e-6

        pred_norm = pred32.norm().clamp_min(eps)

        ref_gap = float(
            (
                (pred32 - ref).norm()
                / pred_norm
            ).detach().cpu()
        )

        # Compare transported anchor against the LAST REAL
        # sampler-consumed velocity. This directly measures
        # the head-transport term missing from VAS.
        state = getattr(
            transformer,
            "velocity_skip_state",
            None,
        ) or {}

        hist = state.get("history", [])

        transport_rel = None

        if hist:
            _, _, last_real_v = _velocity_history_item(hist[-1])

            last_real_v = last_real_v.to(
                device=ref.device,
                dtype=torch.float32,
            )

            transport_rel = float(
                (
                    (ref - last_real_v).norm()
                    / last_real_v.norm().clamp_min(eps)
                ).detach().cpu()
            )

        print(
            "[WAN_HTS] "
            f"step={int(step)} "
            f"anchor={anchor_step} "
            f"h={h} "
            f"a={a:.4f} "
            f"kappa={kappa:.6f} "
            f"sccv_ref_rel={ref_gap:.6f} "
            f"head_transport_rel="
            f"{transport_rel if transport_rel is not None else 'NA'}"
        )

    return out.to(dtype=sccv_pred.dtype)



# VELO_HTR_RESIDUAL_20260823

def _velo_htr_cfg_transport(
    transformer,
    cond_h,
    uncond_h,
    timestep,
    latents,
    guidance_scale,
    do_cfg,
):
    cond = _velo_hts_head_transport_one(
        transformer,
        cond_h,
        timestep,
        tuple(latents.shape),
    ).float()

    if not do_cfg:
        return cond

    if uncond_h is None:
        raise RuntimeError("HTR missing uncond hidden anchor.")

    uncond = _velo_hts_head_transport_one(
        transformer,
        uncond_h,
        timestep,
        tuple(latents.shape),
    ).float()

    return (
        uncond
        + float(guidance_scale)
        * (cond-uncond)
    )


def _velo_htr_record_real(
    transformer,
    actual_pred,
    step,
    coord,
    timestep,
    latents,
    guidance_scale,
    do_cfg,
):
    env=__import__("os").environ

    enabled=env.get("VELO_HTR_ENABLE","0")=="1"
    trace=env.get("VELO_HTR_TRACE","0")=="1"

    if not enabled and not trace:
        return

    pc=getattr(
        transformer,
        "_velo_htr_prev_hidden_cond",
        None,
    )
    ps=getattr(
        transformer,
        "_velo_htr_prev_step_cond",
        None,
    )
    px=getattr(
        transformer,
        "_velo_htr_prev_coord_cond",
        None,
    )

    if pc is None or ps is None or px is None:
        return

    pu=None

    if do_cfg:
        pu=getattr(
            transformer,
            "_velo_htr_prev_hidden_uncond",
            None,
        )
        pus=getattr(
            transformer,
            "_velo_htr_prev_step_uncond",
            None,
        )
        pux=getattr(
            transformer,
            "_velo_htr_prev_coord_uncond",
            None,
        )

        if pu is None:
            raise RuntimeError("HTR previous uncond anchor missing.")

        if int(pus)!=int(ps):
            raise RuntimeError(
                f"HTR prev CFG step desync: {ps} vs {pus}"
            )

        if abs(float(pux)-float(px))>1e-8:
            raise RuntimeError("HTR prev CFG coord desync.")

    ref=_velo_htr_cfg_transport(
        transformer,
        pc,
        pu,
        timestep,
        latents,
        guidance_scale,
        do_cfg,
    )

    gap=float(coord)-float(px)

    if gap <= 1e-8:
        raise RuntimeError(
            f"HTR non-positive anchor gap: {gap}"
        )

    actual=actual_pred.detach().float()
    residual=actual-ref

    state=getattr(
        transformer,
        "_velo_htr_state",
        None,
    )

    # Closed-loop trust:
    # evaluate the PREVIOUS residual tangent using the
    # newly observed real anchor.
    tau=1.0
    tau_obs=None

    if state is not None:
        old_g=state.get("g",None)
        old_anchor_coord=state.get(
            "anchor_coord",None
        )

        if (
            old_g is not None
            and old_anchor_coord is not None
            and abs(float(old_anchor_coord)-float(px))<1e-8
        ):
            pred_res=(
                gap
                * old_g.to(
                    device=residual.device,
                    dtype=torch.float32,
                )
            )

            den=(pred_res*pred_res).sum().clamp_min(1e-12)

            tau_raw=(
                (residual*pred_res).sum()
                / den
            )

            tau_obs=float(
                tau_raw.detach().cpu()
            )

            tau=max(0.0,min(1.0,tau_obs))

    g=(residual/gap).detach()

    transformer._velo_htr_state={
        "g":g,
        "tau":float(tau),
        "anchor_step":int(step),
        "anchor_coord":float(coord),
        "source_gap":float(gap),
    }

    if trace:
        eps=1e-6
        rel=float(
            (
                residual.norm()
                / actual.norm().clamp_min(eps)
            ).detach().cpu()
        )

        # VELO_NARROW_RAVR_CAPTURE_20260824
        if (
            env.get("VELO_NARROW_RAVR_ENABLE","0")=="1"
            and tau_obs is not None
        ):
            stats=getattr(
                transformer,
                "_velo_narrow_ravr_stats",
                None,
            )

            if stats is None:
                stats={}
                transformer._velo_narrow_ravr_stats=stats

            stats[int(step)]={
                "tau_raw":float(tau_obs),
                "residual_rel":float(rel),
            }

        print(
            "[WAN_HTR_ANCHOR] "
            f"step={int(step)} "
            f"prev={int(ps)} "
            f"gap={gap:.8f} "
            f"tau={tau:.6f} "
            f"tau_raw="
            f"{tau_obs if tau_obs is not None else 'NA'} "
            f"residual_rel={rel:.6f}"
        )



# ============================================================
# VELO_NARROW_RAVR_ONLINE_20260824
# ============================================================

def _velo_narrow_ravr_reset(transformer):
    env=__import__("os").environ

    transformer._velo_narrow_ravr_stats={}
    transformer._velo_narrow_ravr_route=None

    # Start every prompt exactly from baseline configuration.
    env["VELO_HTS_ENABLE"]="0"
    env["VELO_HTS_A"]="0.15"

    env["VELO_TMR_GAIN"]="1.0"
    env["VELO_TMR_CLIP_RATIO"]="0.015"


def _velo_narrow_ravr_decide(transformer):
    env=__import__("os").environ

    cached=getattr(
        transformer,
        "_velo_narrow_ravr_route",
        None,
    )

    if cached is not None:
        return cached

    stats=getattr(
        transformer,
        "_velo_narrow_ravr_stats",
        {},
    )

    missing=[
        x for x in (3,4,5)
        if x not in stats
    ]

    if missing:
        raise RuntimeError(
            "Narrow-RAVR missing anchor statistics: "
            f"{missing}"
        )

    t3=float(stats[3]["tau_raw"])
    t4=float(stats[4]["tau_raw"])
    t5=float(stats[5]["tau_raw"])

    r4=float(stats[4]["residual_rel"])
    r5=float(stats[5]["residual_rel"])

    # --------------------------------------------------------
    # Frozen Narrow-RAVR router.
    # No prompt text.
    # No future information.
    # --------------------------------------------------------

    if t4 > 0.25:

        route="HTS"

    else:

        old_motion_gate=(
            -0.20 < t4 < -0.05
            and r4 > 0.14
        )

        bus_like=(
            t5 > 0.10
        )

        zebra_like=(
            t3 < -0.30
            and t5 < -0.15
            and r5 < 0.15
        )

        if (
            old_motion_gate
            and (bus_like or zebra_like)
        ):
            route="MOTION"

        else:
            route="BASE"

    # --------------------------------------------------------
    # All three branches remain EXACT NFE10.
    # --------------------------------------------------------

    _ravr_nfe=int(
        env.get("VELO_NARROW_RAVR_NFE","10")
    )

    if _ravr_nfe==10:
        _base_steps=[
            0,1,2,3,4,5,
            9,15,23,34,
        ]
        _motion_steps=[
            0,1,2,3,4,5,
            6,9,15,23,
        ]

    elif _ravr_nfe==14:
        _base_steps=[
            0,1,2,3,4,5,
            7,10,13,17,22,27,33,39,
        ]
        _motion_steps=[
            0,1,2,3,4,5,6,
            7,10,13,17,22,27,33,
        ]

    else:
        raise RuntimeError(
            f"Unsupported Narrow-RAVR NFE={_ravr_nfe}"
        )

    if route=="MOTION":

        steps=_motion_steps

        env["VELO_HTS_ENABLE"]="0"

        env["VELO_TMR_GAIN"]="1.03"
        env["VELO_TMR_CLIP_RATIO"]="0.016"

    elif route=="HTS":

        steps=_base_steps

        env["VELO_TMR_GAIN"]="1.0"
        env["VELO_TMR_CLIP_RATIO"]="0.015"

        env["VELO_HTS_ENABLE"]="1"
        env["VELO_HTS_A"]="0.15"

    else:

        steps=_base_steps

        env["VELO_HTS_ENABLE"]="0"

        env["VELO_TMR_GAIN"]="1.0"
        env["VELO_TMR_CLIP_RATIO"]="0.015"

    transformer.velocity_skip_actual_steps=set(steps)

    transformer._velo_narrow_ravr_route=route

    print(
        "[WAN_NARROW_RAVR] "
        f"route={route} "
        f"tau3={t3:+.6f} "
        f"tau4={t4:+.6f} "
        f"tau5={t5:+.6f} "
        f"res4={r4:.6f} "
        f"res5={r5:.6f} "
        f"anchors={steps}"
    )

    return route


def _velo_htr_predict(
    transformer,
    sccv_pred,
    step,
    coord,
    timestep,
    latents,
    guidance_scale,
    do_cfg,
):
    env=__import__("os").environ

    enabled=env.get("VELO_HTR_ENABLE","0")=="1"
    trace=env.get("VELO_HTR_TRACE","0")=="1"

    if not enabled and not trace:
        return sccv_pred

    state=getattr(
        transformer,
        "_velo_htr_state",
        None,
    )

    if state is None:
        return sccv_pred

    ch=getattr(
        transformer,
        "_velo_hts_anchor_hidden_cond",
        None,
    )
    cs=getattr(
        transformer,
        "_velo_hts_anchor_step_cond",
        None,
    )
    cc=getattr(
        transformer,
        "_velo_hts_anchor_coord_cond",
        None,
    )

    if ch is None or cs is None or cc is None:
        raise RuntimeError(
            f"HTR missing current real anchor at step={step}"
        )

    if int(cs)!=int(state["anchor_step"]):
        raise RuntimeError(
            "HTR hidden/state anchor mismatch: "
            f"{cs} vs {state['anchor_step']}"
        )

    uh=None

    if do_cfg:
        uh=getattr(
            transformer,
            "_velo_hts_anchor_hidden_uncond",
            None,
        )
        us=getattr(
            transformer,
            "_velo_hts_anchor_step_uncond",
            None,
        )

        if uh is None or int(us)!=int(cs):
            raise RuntimeError("HTR current CFG anchor desync.")

    ref=_velo_htr_cfg_transport(
        transformer,
        ch,
        uh,
        timestep,
        latents,
        guidance_scale,
        do_cfg,
    )

    target_gap=float(coord)-float(cc)

    if target_gap < -1e-8:
        raise RuntimeError(
            f"HTR negative target gap: {target_gap}"
        )

    g=state["g"].to(
        device=ref.device,
        dtype=torch.float32,
    )

    tau=float(state.get("tau",1.0))

    residual_pred=(
        tau
        * target_gap
        * g
    )

    out=ref+residual_pred

    if trace:
        eps=1e-6
        s=sccv_pred.float()

        vs_sccv=float(
            (
                (out-s).norm()
                / s.norm().clamp_min(eps)
            ).detach().cpu()
        )

        res_rel=float(
            (
                residual_pred.norm()
                / ref.norm().clamp_min(eps)
            ).detach().cpu()
        )

        ratio=(
            target_gap
            / max(float(state["source_gap"]),1e-12)
        )

        print(
            "[WAN_HTR] "
            f"step={int(step)} "
            f"anchor={int(cs)} "
            f"tau={tau:.6f} "
            f"gap_ratio={ratio:.6f} "
            f"residual_rel={res_rel:.6f} "
            f"vs_sccv_rel={vs_sccv:.6f}"
        )

    if enabled:
        return out.to(sccv_pred.dtype)

    return sccv_pred


def _reset_velocity_skip_runtime(transformer) -> None:
    """Prevent trajectory state from leaking between prompts or repeated seeds."""
    transformer.velocity_skip_state = None
    transformer.velocity_skip_trace = []
    transformer.latent_feedback_state = None
    transformer.latent_feedback_trace = []
    transformer.guidance_residual_cache = None
    transformer.guidance_residual_anchor_steps_taken = []
    transformer.actual_forward_counter = 0
    transformer.actual_forward_counter_uncond = 0
    transformer.cnt = 0
    transformer.cnt_uncond = 0
    transformer.num_consecutive_cached_steps = 0
    transformer.num_consecutive_cached_steps_uncond = 0
    transformer.tail_actual_steps = []
    transformer.tail_actual_steps_uncond = []
    transformer.last_actual_forward_cond = False
    transformer.last_actual_forward_uncond = False

    transformer._velo_htr_state=None

    for _velo_htr_name in (
        "_velo_htr_prev_hidden_cond",
        "_velo_htr_prev_hidden_uncond",
        "_velo_htr_prev_step_cond",
        "_velo_htr_prev_step_uncond",
        "_velo_htr_prev_coord_cond",
        "_velo_htr_prev_coord_uncond",
    ):
        setattr(
            transformer,
            _velo_htr_name,
            None,
        )

    # HTS: never leak a real-feature anchor across prompts.
    for _velo_hts_name in (
        "_velo_hts_anchor_hidden_cond",
        "_velo_hts_anchor_hidden_uncond",
        "_velo_hts_anchor_step_cond",
        "_velo_hts_anchor_step_uncond",
        "_velo_hts_anchor_coord_cond",
        "_velo_hts_anchor_coord_uncond",
    ):
        setattr(transformer, _velo_hts_name, None)


def _velocity_skip_raw_kwargs(transformer) -> dict:
    return {
        "predictor": str(getattr(transformer, "velocity_skip_predictor", "linear") or "linear"),
        "blend": float(getattr(transformer, "velocity_skip_blend", 0.35)),
        "forecast_clip_ratio": float(getattr(transformer, "velocity_skip_forecast_clip_ratio", 0.0) or 0.0),
        "curvature_gain": float(getattr(transformer, "velocity_skip_curvature_gain", 0.0) or 0.0),
        "curvature_clip_ratio": float(getattr(transformer, "velocity_skip_curvature_clip_ratio", 0.0) or 0.0),
        "curvature_decay": float(getattr(transformer, "velocity_skip_curvature_decay", 12.0) or 12.0),
        "forecast_low_freq_ratio": float(getattr(transformer, "velocity_skip_forecast_low_freq_ratio", 1.0) or 1.0),
        "ablation_arm": str(getattr(transformer, "velocity_skip_ablation_arm", "") or "").lower(),
        "ablation_alpha_t": float(getattr(transformer, "velocity_skip_ablation_alpha_t", 0.30)),
        "ablation_alpha_c": float(getattr(transformer, "velocity_skip_ablation_alpha_c", 0.35)),
        "ablation_h_c": float(getattr(transformer, "velocity_skip_ablation_h_c", 12.0)),
        "ablation_alpha": float(getattr(transformer, "velocity_skip_ablation_alpha", 1.0)),
        "ablation_cap_ratio": float(getattr(transformer, "velocity_skip_ablation_cap_ratio", 0.0)),
    }


def _velocity_skip_predict_raw(
    history,
    step: int,
    coord: Optional[float] = None,
    blend: float = 0.35,
    predictor: str = "linear",
    forecast_clip_ratio: float = 0.0,
    curvature_gain: float = 0.0,
    curvature_clip_ratio: float = 0.0,
    curvature_decay: float = 12.0,
    forecast_low_freq_ratio: float = 1.0,
    ablation_arm: str = "",
    ablation_alpha_t: float = 0.30,
    ablation_alpha_c: float = 0.35,
    ablation_h_c: float = 12.0,
    ablation_alpha: float = 1.0,
    ablation_cap_ratio: float = 0.0,
):
    """Scheduler-coordinate velocity proposal.

    Empty ``ablation_arm`` preserves the pre-existing main implementation.  The
    six named ablation arms make the requested core T/C arithmetic explicit;
    residual calibration remains in ``_velocity_skip_predict`` and is therefore
    identical and branch-local for every arm.
    """
    if not history:
        return None, None
    step = int(step)
    coord = float(step if coord is None else coord)
    if len(history) == 1:
        s1, c1, y1 = _velocity_history_item(history[-1])
        return y1, {"k": 0.0, "source_gap": 0, "source_gap_coord": 0.0,
                    "target_gap_coord": max(coord-c1, 0.0), "mode": "hold"}

    predictor = str(predictor or "linear").lower()
    s0, c0, y0 = _velocity_history_item(history[-2])
    s1, c1, y1 = _velocity_history_item(history[-1])
    source_gap_coord = max(float(c1-c0), 1e-8)
    target_gap_coord = max(float(coord-c1), 0.0)
    source_gap_steps = max(int(s1)-int(s0), 1)
    tau = max(step-int(s1), 0)
    k = target_gap_coord/source_gap_coord
    slope=(y1-y0)/source_gap_coord
    t_raw=_latent_feedback_low_frequency(target_gap_coord*slope, forecast_low_freq_ratio)
    c_raw=torch.zeros_like(t_raw)
    previous_gap_coord=None
    if len(history) >= 3:
        s_prev,c_prev,y_prev=_velocity_history_item(history[-3])
        previous_gap_coord=max(float(c0-c_prev),1e-8)
        previous_slope=(y0-y_prev)/previous_gap_coord
        mean_gap=max(0.5*(previous_gap_coord+source_gap_coord),1e-8)
        second_derivative=(slope-previous_slope)/mean_gap
        c_raw=_latent_feedback_low_frequency(0.5*(target_gap_coord**2)*second_derivative, forecast_low_freq_ratio)

    arm=str(ablation_arm or "").lower()
    if arm == "simple_cap":
        # One gain and one norm bound on the combined raw increment.  This
        # branch does not enter the sequential trend/curvature admission path.
        delta = float(ablation_alpha) * (t_raw + c_raw)
        delta, rel, clipped = _velocity_skip_clip_relative(
            delta, y1, max(float(ablation_cap_ratio), 0.0)
        )
        return y1 + delta, {
            "mode": "wan_simple_shrink_cap",
            "ablation_arm": arm,
            "formula": "nu2 + C_r(alpha * (T + C); nu2)",
            "k": float(k),
            "source_gap": int(source_gap_steps),
            "source_gap_coord": float(source_gap_coord),
            "target_gap_coord": float(target_gap_coord),
            "previous_gap_coord": previous_gap_coord,
            "tau_sampling_steps": int(tau),
            "alpha": float(ablation_alpha),
            "cap_ratio": float(ablation_cap_ratio),
            "core_increment_rel_l2": float(rel),
            "core_clipped": bool(clipped),
            "core_caps_enabled": True,
            "trend_cap_enabled": False,
            "curvature_cap_enabled": False,
            "horizon_attenuation_enabled": False,
        }
    # Explicit six-arm controlled comparison. T and C below are unadmitted
    # scheduler-coordinate increments; no core cap is invoked in the first four
    # arms. H_C is frozen from the prior curvature horizon (12 sampling steps).
    if arm in {"raw", "uniform", "horizon", "order", "structured", "structured_state"}:
        a_t=float(ablation_alpha_t); a_c=float(ablation_alpha_c); h_c=max(float(ablation_h_c),1e-8)
        formula=""
        trend=t_raw
        curvature=c_raw
        trend_clipped=curvature_clipped=False
        if arm == "raw":
            trend_scale=1.0; curvature_scale=1.0; formula="T + C"
            pred=y1 + trend + curvature
        elif arm == "uniform":
            trend_scale=a_t; curvature_scale=a_t; formula="alpha_T * (T + C)"
            pred=y1 + a_t*(trend+curvature)
        elif arm == "horizon":
            horizon_scale=a_t/(1.0+float(tau)/h_c)
            trend_scale=horizon_scale; curvature_scale=horizon_scale
            formula="alpha_T / (1 + tau/H_C) * (T + C)"
            pred=y1 + horizon_scale*(trend+curvature)
        elif arm == "order":
            trend_scale=a_t; curvature_scale=a_c; formula="alpha_T*T + alpha_C*C"
            pred=y1 + a_t*trend + a_c*curvature
        else:
            # Main-method sequential admission: trend is admitted first, then
            # only curvature is horizon-attenuated and capped against the
            # trend-updated velocity. This is the sole core-cap path.
            trend_scale=a_t; curvature_scale=a_c/(1.0+float(tau)/h_c)
            trend_delta=trend_scale*trend
            trend_delta,_,trend_clipped=_velocity_skip_clip_relative(trend_delta,y1,max(float(forecast_clip_ratio),0.0))
            trend_updated=y1+trend_delta
            curvature_delta=curvature_scale*curvature
            curvature_delta,_,curvature_clipped=_velocity_skip_clip_relative(curvature_delta,trend_updated,max(float(curvature_clip_ratio),0.0))
            pred=trend_updated+curvature_delta
            formula="sequential trend admission; curvature-only horizon attenuation and cap after trend"
        info={
            "mode":"wan_formula_ablation", "ablation_arm":arm, "formula":formula,
            "k":float(k),"source_gap":int(source_gap_steps),"source_gap_coord":float(source_gap_coord),
            "target_gap_coord":float(target_gap_coord),"previous_gap_coord":previous_gap_coord,
            "tau_sampling_steps":int(tau),"alpha_t":a_t,"alpha_c":a_c,"h_c":h_c,
            "trend_scale":float(trend_scale),"curvature_scale":float(curvature_scale),
            "forecast_clipped":bool(trend_clipped),"curvature_clipped":bool(curvature_clipped),
            "core_caps_enabled":bool(arm in {"structured","structured_state"}),
            "curvature_cap_reference":"trend_updated_velocity" if arm in {"structured","structured_state"} else None,
        }
        return pred,info

    # Pre-existing main predictor, byte-for-byte arithmetic for all non-ablation uses.
    blend=max(0.0,min(float(blend),1.0))
    linear_delta=blend*t_raw
    linear_delta,linear_rel,linear_clipped=_velocity_skip_clip_relative(linear_delta,y1,max(float(forecast_clip_ratio),0.0))
    pred=y1+linear_delta
    info={"k":float(k),"source_gap":int(source_gap_steps),"source_gap_coord":float(source_gap_coord),"target_gap_coord":float(target_gap_coord),"mode":"scheduler_normalized_linear","forecast_rel_l2":float(linear_rel),"forecast_clipped":bool(linear_clipped),"curvature_rel_l2":0.0,"curvature_clipped":False}
    if predictor in {"curvature","quadratic","sccv"} and len(history)>=3 and curvature_gain!=0.0:
        decay=1.0/(1.0+float(tau)/max(float(curvature_decay),1e-6))
        curvature_delta=c_raw*float(curvature_gain)*float(decay)
        curvature_delta,curvature_rel,curvature_clipped=_velocity_skip_clip_relative(curvature_delta,pred,max(float(curvature_clip_ratio),0.0))
        pred=pred+curvature_delta.to(pred.dtype)
        info.update({"mode":"scheduler_normalized_sccv","previous_gap_coord":float(previous_gap_coord),"curvature_rel_l2":float(curvature_rel),"curvature_clipped":bool(curvature_clipped)})
    return pred,info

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
        getattr(transformer, "velocity_skip_trace_mode", "summary") or "summary"
    ).lower()
    full_trace = trace_mode == "full"
    base = noise_pred.detach().to(torch.float32)
    coord = float(step if coord is None else coord)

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
            float(getattr(transformer, "velocity_skip_low_freq_ratio", 1.0)),
        ).to(torch.float32)
        gain = max(
            float(getattr(transformer, "velocity_skip_residual_gain", 0.35)),
            1e-6,
        )
        clip_ratio = float(
            getattr(transformer, "velocity_skip_clip_ratio", 0.025) or 0.0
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
        state["last_residual_rel_l2"] = float(residual_info["rel_l2"])
        state["last_stored_residual_rel_l2"] = float(
            residual_info["stored_rel_l2"]
        )
        state["last_residual_alignment"] = float(
            residual_info["alignment"]
        )

        detail_info = None
        if bool(
            getattr(transformer, "velocity_skip_detail_feedback", False)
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
                "coord": float(coord),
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
                    if detail_info is not None
                    else None
                ),
                "detail_stored_rel_l2": (
                    detail_info["stored_rel_l2"]
                    if detail_info is not None
                    else None
                ),
                "detail_alignment": (
                    detail_info["alignment"]
                    if detail_info is not None
                    else None
                ),
                "detail_reliability": float(
                    state.get("detail_reliability", 0.0)
                ),
            })

    history.append((int(step), float(coord), base.detach()))
    max_history = max(
        2, int(getattr(transformer, "velocity_skip_history", 2))
    )
    if len(history) > max_history:
        del history[:-max_history]
    state["last_actual_step"] = int(step)
    state["last_actual_coord"] = float(coord)
    state.setdefault("actual_steps", []).append(int(step))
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
    coord = float(step if coord is None else coord)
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
        0.0, min(1.0, float(state.get("reliability", 0.0)))
    )
    gain_base = float(
        getattr(transformer, "velocity_skip_residual_gain", 0.35)
    )
    last_actual = state.get("last_actual_step")
    last_actual_coord = state.get("last_actual_coord")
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
                device=device, dtype=torch.float32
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
        min(1.0, float(state.get("detail_reliability", 0.0))),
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
                device=device, dtype=torch.float32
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
            "coord": float(coord),
            "event": "skip",
            "mode": info.get("mode") if info else None,
            "k": info.get("k") if info else None,
            "source_gap_coord": (
                info.get("source_gap_coord") if info else None
            ),
            "target_gap_coord": (
                info.get("target_gap_coord") if info else None
            ),
            "last_actual_coord": (
                float(last_actual_coord)
                if last_actual_coord is not None
                else None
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



# VELO_GDSCCV_V2_20260822
#
# Guidance-Decomposed SCCV.
#
# Existing joint SCCV remains untouched and is always the fallback.
#
# At REAL CFG anchors:
#
#   u_t = unconditional velocity
#   g_t = conditional - unconditional
#
# We maintain independent SCCV histories for u and g.
#
# At skipped steps:
#
#   v_sep = u_hat + guidance_scale * g_hat
#
# and reliability-fuse v_sep with the ORIGINAL joint SCCV:
#
#   v = v_joint + trust * clip(v_sep - v_joint)
#
# No additional DiT forward.
# No VBench / prompt / temporal-specific signal.


def _velo_gds_enabled():
    import os
    return (
        os.environ.get(
            "VELO_GDSCCV_ENABLE",
            "0",
        )
        == "1"
    )


def _velo_gds_new_branch():
    return {
        "history": [],
        "residual_ema": None,
        "reliability": 0.0,
        "has_reliability": False,
        "last_actual_step": None,
    }


def _velo_gds_get_states(transformer):
    states = getattr(
        transformer,
        "_velo_gdsccv_states_v2",
        None,
    )

    if states is None:
        states = {
            "u": _velo_gds_new_branch(),
            "g": _velo_gds_new_branch(),
        }

        transformer._velo_gdsccv_states_v2 = (
            states
        )

    return states


def _velo_gds_clip_relative(
    delta,
    reference,
    ratio,
):
    ratio = float(ratio)

    if ratio <= 0.0:
        return delta, 0.0, False

    ref = reference.float()
    d = delta.float()

    ref_norm = (
        ref.flatten(1)
        .norm(dim=1)
        .clamp_min(1e-8)
    )

    d_norm = (
        d.flatten(1)
        .norm(dim=1)
        .clamp_min(1e-8)
    )

    rel = d_norm / ref_norm

    max_rel = torch.full_like(
        rel,
        ratio,
    )

    scale = torch.minimum(
        torch.ones_like(rel),
        max_rel / rel.clamp_min(1e-8),
    )

    view = scale

    while view.ndim < d.ndim:
        view = view.unsqueeze(-1)

    clipped = bool(
        (scale < 0.999999)
        .any()
        .item()
    )

    return (
        d * view,
        float(rel.mean().item()),
        clipped,
    )


def _velo_gds_calibrate_branch(
    transformer,
    branch,
    actual,
    step,
    coord,
):
    import os

    actual = actual.detach().float()

    history = branch["history"]

    # Counterfactual SCCV prediction:
    # what would this branch have predicted
    # before seeing the REAL anchor?
    pred, _ = _velocity_skip_predict_raw(
        history,
        int(step),
        coord=float(coord),
        **_velocity_skip_raw_kwargs(
            transformer
        ),
    )

    if pred is not None:
        pred = pred.to(
            device=actual.device,
            dtype=torch.float32,
        )

        residual = (
            actual - pred
        )

        # Anchor predictive error => reliability.
        actual_norm = (
            actual.flatten(1)
            .norm(dim=1)
            .clamp_min(1e-8)
        )

        err_norm = (
            residual.flatten(1)
            .norm(dim=1)
        )

        rel_err = (
            err_norm / actual_norm
        ).mean()

        # Smooth, bounded and parameter-light:
        # error=0 -> 1
        # error=1 -> 0.5
        anchor_rel = float(
            1.0
            / (
                1.0
                + float(rel_err.item())
            )
        )

        rel_beta = float(
            os.environ.get(
                "VELO_GDSCCV_REL_BETA",
                "0.80",
            )
        )

        if branch["has_reliability"]:
            branch["reliability"] = (
                rel_beta
                * float(branch["reliability"])
                + (1.0 - rel_beta)
                * anchor_rel
            )
        else:
            branch["reliability"] = (
                anchor_rel
            )
            branch["has_reliability"] = True

        # Branch-specific anchor innovation EMA.
        res_beta = float(
            os.environ.get(
                "VELO_GDSCCV_RES_BETA",
                "0.80",
            )
        )

        old = branch[
            "residual_ema"
        ]

        if old is None:
            branch[
                "residual_ema"
            ] = residual.detach()
        else:
            branch[
                "residual_ema"
            ] = (
                res_beta
                * old.to(
                    device=residual.device,
                    dtype=torch.float32,
                )
                + (1.0 - res_beta)
                * residual
            ).detach()

    history.append(
        (
            int(step),
            float(coord),
            actual.detach(),
        )
    )

    max_history = max(
        3,
        int(
            getattr(
                transformer,
                "velocity_skip_history",
                3,
            )
        ),
    )

    if len(history) > max_history:
        del history[:-max_history]

    branch["last_actual_step"] = (
        int(step)
    )


def _velo_gds_calibrate(
    transformer,
    uncond,
    cond,
    step,
    coord,
):
    if not _velo_gds_enabled():
        return

    # New sample.
    if int(step) == 0:
        transformer._velo_gdsccv_states_v2 = {
            "u": _velo_gds_new_branch(),
            "g": _velo_gds_new_branch(),
        }

        transformer._velo_gdsccv_print_count_v2 = 0

    states = _velo_gds_get_states(
        transformer
    )

    u = uncond.detach().float()

    # Guidance residual, NOT guided output.
    g = (
        cond.detach().float()
        - u
    )

    _velo_gds_calibrate_branch(
        transformer,
        states["u"],
        u,
        step,
        coord,
    )

    _velo_gds_calibrate_branch(
        transformer,
        states["g"],
        g,
        step,
        coord,
    )


def _velo_gds_predict_branch(
    transformer,
    branch,
    step,
    coord,
    device,
):
    import os

    history = branch["history"]

    pred, _ = _velocity_skip_predict_raw(
        history,
        int(step),
        coord=float(coord),
        **_velocity_skip_raw_kwargs(
            transformer
        ),
    )

    if pred is None:
        return None, 0.0

    pred = pred.to(
        device=device,
        dtype=torch.float32,
    )

    reliability = (
        float(branch["reliability"])
        if branch["has_reliability"]
        else 0.0
    )

    reliability = max(
        0.0,
        min(
            1.0,
            reliability,
        ),
    )

    ema = branch[
        "residual_ema"
    ]

    last_actual = branch[
        "last_actual_step"
    ]

    # Keep the same self-calibration idea as SCCV,
    # but separately for each CFG component.
    if (
        ema is not None
        and last_actual is not None
        and reliability > 0.0
    ):
        gap = max(
            int(step)
            - int(last_actual),
            0,
        )

        decay_tau = max(
            float(
                getattr(
                    transformer,
                    "velocity_skip_decay",
                    8.0,
                )
            ),
            1e-6,
        )

        decay = (
            1.0
            / (
                1.0
                + float(gap)
                / decay_tau
            )
        )

        base_gain = float(
            getattr(
                transformer,
                "velocity_skip_residual_gain",
                0.35,
            )
        )

        gain = (
            base_gain
            * reliability
            * decay
        )

        residual = (
            ema.to(
                device=device,
                dtype=torch.float32,
            )
            * gain
        )

        branch_clip = float(
            os.environ.get(
                "VELO_GDSCCV_BRANCH_CLIP",
                "0.05",
            )
        )

        residual, _, _ = (
            _velo_gds_clip_relative(
                residual,
                pred,
                branch_clip,
            )
        )

        pred = pred + residual

    return pred, reliability


def _velo_gds_fuse(
    transformer,
    joint,
    step,
    coord,
    guidance_scale,
):
    import os
    import math

    if not _velo_gds_enabled():
        return joint

    states = _velo_gds_get_states(
        transformer
    )

    u_pred, r_u = (
        _velo_gds_predict_branch(
            transformer,
            states["u"],
            step,
            coord,
            joint.device,
        )
    )

    g_pred, r_g = (
        _velo_gds_predict_branch(
            transformer,
            states["g"],
            step,
            coord,
            joint.device,
        )
    )

    if (
        u_pred is None
        or g_pred is None
    ):
        return joint

    sep = (
        u_pred
        + float(guidance_scale)
        * g_pred
    )

    joint32 = joint.float()

    # Both components need to be trustworthy.
    trust = math.sqrt(
        max(r_u, 0.0)
        * max(r_g, 0.0)
    )

    trust *= float(
        os.environ.get(
            "VELO_GDSCCV_BLEND_MAX",
            "1.0",
        )
    )

    trust = max(
        0.0,
        min(
            1.0,
            trust,
        ),
    )

    delta = (
        sep - joint32
    )

    fuse_clip = float(
        os.environ.get(
            "VELO_GDSCCV_FUSE_CLIP",
            "0.10",
        )
    )

    delta, raw_rel, clipped = (
        _velo_gds_clip_relative(
            delta,
            joint32,
            fuse_clip,
        )
    )

    out = (
        joint32
        + trust * delta
    )

    n = int(
        getattr(
            transformer,
            "_velo_gdsccv_print_count_v2",
            0,
        )
    )

    if n < 24:
        print(
            "[WAN_GDSCCV_V2] "
            f"step={int(step)} "
            f"ru={r_u:.4f} "
            f"rg={r_g:.4f} "
            f"trust={trust:.4f} "
            f"raw_rel={raw_rel:.4f} "
            f"clipped={int(clipped)}"
        )

    transformer._velo_gdsccv_print_count_v2 = (
        n + 1
    )

    return out.to(
        dtype=joint.dtype
    )




# VELO_AVTEST_20260822
#
# MeanCache-style fixed-schedule average-velocity adaptation.
#
# DIAGNOSTIC / BASELINE ONLY.
# NOT a claimed VeloForesight contribution.
#
# Existing SCCV / StateCons are untouched when disabled.


def _velo_avtest_on():
    import os
    return (
        os.environ.get(
            "VELO_AVTEST_ENABLE",
            "0",
        ) == "1"
    )


def _velo_avtest_sigma(
    scheduler,
    step,
):
    s = scheduler.sigmas[int(step)]

    if torch.is_tensor(s):
        return float(
            s.detach()
            .float()
            .cpu()
            .item()
        )

    return float(s)


def _velo_avtest_record(
    transformer,
    scheduler,
    step,
    latents,
    velocity,
):
    if not _velo_avtest_on():
        return

    if int(step) == 0:
        transformer._velo_avtest_state = {
            "anchor": None,
            "jvp": None,
        }
        transformer._velo_avtest_print = 0

    state = getattr(
        transformer,
        "_velo_avtest_state",
        None,
    )

    if state is None:
        state = {
            "anchor": None,
            "jvp": None,
        }
        transformer._velo_avtest_state = state

    sigma = _velo_avtest_sigma(
        scheduler,
        step,
    )

    x = (
        latents.detach()
        .to(torch.float32)
    )

    v = (
        velocity.detach()
        .to(
            device=x.device,
            dtype=torch.float32,
        )
    )

    prev = state.get("anchor")

    if prev is not None:
        ds = float(
            sigma - prev["sigma"]
        )

        if abs(ds) > 1e-8:
            # MeanCache-style cached JVP:
            #
            # J ~= [x_t - x_r - (t-r)v_r] / (t-r)^2
            jvp = (
                x
                - prev["x"].to(
                    device=x.device,
                    dtype=torch.float32,
                )
                - ds
                * prev["v"].to(
                    device=x.device,
                    dtype=torch.float32,
                )
            ) / (ds * ds)

            state["jvp"] = jvp.detach()

    state["anchor"] = {
        "step": int(step),
        "sigma": float(sigma),
        "x": x.detach(),
        "v": v.detach(),
    }


def _velo_avtest_apply(
    transformer,
    scheduler,
    step,
    joint_pred,
):
    import os

    if not _velo_avtest_on():
        return joint_pred

    state = getattr(
        transformer,
        "_velo_avtest_state",
        None,
    )

    if not state:
        return joint_pred

    anchor = state.get("anchor")
    jvp = state.get("jvp")

    if anchor is None or jvp is None:
        return joint_pred

    sigmas = scheduler.sigmas

    if int(step) + 1 >= len(sigmas):
        return joint_pred

    sj = _velo_avtest_sigma(
        scheduler,
        int(step),
    )

    sn = _velo_avtest_sigma(
        scheduler,
        int(step) + 1,
    )

    sa = float(anchor["sigma"])

    va = anchor["v"].to(
        device=joint_pred.device,
        dtype=torch.float32,
    )

    j = jvp.to(
        device=joint_pred.device,
        dtype=torch.float32,
    )

    gamma = float(
        os.environ.get(
            "VELO_AVTEST_GAMMA",
            "1.0",
        )
    )

    # Interval-average velocity of the quadratic
    # trajectory implied by the cached JVP.
    coeff = (
        (sj - sa)
        + (sn - sa)
    )

    v_avg = (
        va
        + gamma * coeff * j
    )

    mode = os.environ.get(
        "VELO_AVTEST_MODE",
        "pure",
    ).lower()

    joint = joint_pred.float()

    if mode == "pure":
        out = v_avg

    elif mode == "blend":
        blend = float(
            os.environ.get(
                "VELO_AVTEST_BLEND",
                "0.5",
            )
        )

        out = (
            joint
            + blend * (v_avg - joint)
        )

    else:
        raise ValueError(
            f"bad VELO_AVTEST_MODE={mode}"
        )

    rel = float(
        (
            (v_avg - joint)
            .flatten(1)
            .norm(dim=1)
            /
            joint.flatten(1)
            .norm(dim=1)
            .clamp_min(1e-8)
        )
        .mean()
        .item()
    )

    n = int(
        getattr(
            transformer,
            "_velo_avtest_print",
            0,
        )
    )

    if n < 30:
        print(
            "[WAN_AVTEST] "
            f"step={int(step)} "
            f"anchor={anchor['step']} "
            f"sj={sj:.6f} "
            f"sn={sn:.6f} "
            f"coeff={coeff:.6f} "
            f"rel_to_sccv={rel:.6f}"
        )

    transformer._velo_avtest_print = n + 1

    return out.to(
        dtype=joint_pred.dtype
    )


# VELO_ATJP_V2_20260822
#
# Anchor Temporal-Jacobian Projection
#
# Purely additive experimental branch.
# Existing SCCV / StateCons / all prior branches remain untouched.
#
# Real anchors:
#   d_k = D_T v_k
#
# Skipped steps:
#   predict d_t from real-anchor history
#   compare to D_T(v_base)
#   reconstruct minimum-change zero-temporal-mean correction.


def _velo_atjp_on():
    import os
    return (
        os.environ.get(
            "VELO_ATJP_ENABLE",
            "0",
        )
        == "1"
    )


def _velo_atjp_state(transformer):
    st = getattr(
        transformer,
        "_velo_atjp_state_v2",
        None,
    )

    if st is None:
        st = {
            "history": [],
            "reliability": 0.0,
            "has_rel": False,
        }

        transformer._velo_atjp_state_v2 = st

    return st


def _velo_atjp_record(
    transformer,
    step,
    coord,
    velocity,
):
    import os

    if not _velo_atjp_on():
        return

    if velocity.ndim != 5:
        return

    if int(step) == 0:
        transformer._velo_atjp_state_v2 = {
            "history": [],
            "reliability": 0.0,
            "has_rel": False,
        }

        transformer._velo_atjp_print_v2 = 0

    st = _velo_atjp_state(
        transformer
    )

    hist = st["history"]

    v = (
        velocity.detach()
        .to(torch.float32)
    )

    # True temporal Jacobian of the REAL velocity.
    d = (
        v[:, :, 1:]
        - v[:, :, :-1]
    ).detach()

    # Counterfactual prediction before incorporating
    # this real anchor.
    pred, _ = _velocity_skip_predict_raw(
        hist,
        int(step),
        coord=float(coord),
        **_velocity_skip_raw_kwargs(
            transformer
        ),
    )

    if pred is not None:
        pred = pred.to(
            device=d.device,
            dtype=torch.float32,
        )

        err = d - pred

        df = d.flatten(1)
        pf = pred.flatten(1)
        ef = err.flatten(1)

        dn = torch.linalg.vector_norm(
            df,
            dim=1,
        ).clamp_min(1e-8)

        pn = torch.linalg.vector_norm(
            pf,
            dim=1,
        ).clamp_min(1e-8)

        en = torch.linalg.vector_norm(
            ef,
            dim=1,
        )

        rel_err = (
            en / dn
        ).mean()

        cos = (
            (df * pf).sum(dim=1)
            / (dn * pn)
        ).clamp(
            -1.0,
            1.0,
        ).mean()

        # Reliable only if:
        # 1. predicted temporal structure aligns
        # 2. relative error is small
        r = (
            max(
                0.0,
                float(cos.item()),
            )
            /
            (
                1.0
                + float(rel_err.item())
            )
        )

        beta = float(
            os.environ.get(
                "VELO_ATJP_REL_BETA",
                "0.80",
            )
        )

        if st["has_rel"]:
            st["reliability"] = (
                beta
                * float(st["reliability"])
                + (1.0 - beta)
                * r
            )
        else:
            st["reliability"] = r
            st["has_rel"] = True

    hist.append(
        (
            int(step),
            float(coord),
            d,
        )
    )

    max_hist = max(
        3,
        int(
            getattr(
                transformer,
                "velocity_skip_history",
                3,
            )
        ),
    )

    if len(hist) > max_hist:
        del hist[:-max_hist]


def _velo_atjp_apply(
    transformer,
    step,
    coord,
    velocity,
):
    import os

    if not _velo_atjp_on():
        return velocity

    if velocity.ndim != 5:
        return velocity

    st = _velo_atjp_state(
        transformer
    )

    hist = st["history"]

    if len(hist) < 2:
        return velocity

    target, _ = _velocity_skip_predict_raw(
        hist,
        int(step),
        coord=float(coord),
        **_velocity_skip_raw_kwargs(
            transformer
        ),
    )

    if target is None:
        return velocity

    base = velocity.to(torch.float32)

    target = target.to(
        device=base.device,
        dtype=torch.float32,
    )

    # Temporal Jacobian of current SCCV+StateCons output.
    base_d = (
        base[:, :, 1:]
        - base[:, :, :-1]
    )

    error = (
        target - base_d
    )

    # ========================================================
    # Minimum-change temporal reconstruction
    #
    # D_T(corr) = error
    # mean_T(corr) = 0
    #
    # Therefore the frame-common velocity component
    # remains unchanged.
    # ========================================================

    corr = torch.zeros_like(
        base
    )

    corr[:, :, 1:] = torch.cumsum(
        error,
        dim=2,
    )

    corr = (
        corr
        - corr.mean(
            dim=2,
            keepdim=True,
        )
    )

    reliability = (
        float(st["reliability"])
        if st["has_rel"]
        else 0.0
    )

    reliability = max(
        0.0,
        min(
            1.0,
            reliability,
        ),
    )

    gain = float(
        os.environ.get(
            "VELO_ATJP_GAIN",
            "1.0",
        )
    )

    strength = max(
        0.0,
        min(
            1.0,
            gain * reliability,
        ),
    )

    corr = (
        strength * corr
    )

    # ========================================================
    # Relative safety clip
    # ========================================================

    clip_ratio = float(
        os.environ.get(
            "VELO_ATJP_CLIP",
            "0.12",
        )
    )

    bf = base.flatten(1)
    cf = corr.flatten(1)

    bn = torch.linalg.vector_norm(
        bf,
        dim=1,
    ).clamp_min(1e-8)

    cn = torch.linalg.vector_norm(
        cf,
        dim=1,
    ).clamp_min(1e-8)

    rel = (
        cn / bn
    )

    scale = torch.minimum(
        torch.ones_like(rel),
        torch.full_like(
            rel,
            clip_ratio,
        )
        / rel.clamp_min(1e-8),
    )

    view = scale

    while view.ndim < corr.ndim:
        view = view.unsqueeze(-1)

    corr = (
        corr * view
    )

    out = (
        base + corr
    )

    n = int(
        getattr(
            transformer,
            "_velo_atjp_print_v2",
            0,
        )
    )

    if n < 32:
        base_mean = (
            base.mean(
                dim=2
            )
        )

        out_mean = (
            out.mean(
                dim=2
            )
        )

        mean_shift = (
            torch.linalg.vector_norm(
                (
                    out_mean
                    - base_mean
                ).flatten(1),
                dim=1,
            )
            /
            torch.linalg.vector_norm(
                base_mean.flatten(1),
                dim=1,
            ).clamp_min(1e-8)
        ).mean()

        print(
            "[WAN_ATJP_V2] "
            f"step={int(step)} "
            f"reliability={reliability:.5f} "
            f"strength={strength:.5f} "
            f"raw_corr_rel={float(rel.mean()):.5f} "
            f"clipped={int((scale < 0.999999).any().item())} "
            f"mean_shift={float(mean_shift):.8f}"
        )

    transformer._velo_atjp_print_v2 = (
        n + 1
    )

    return out.to(
        dtype=velocity.dtype
    )



# VELO_CFGSEM_TRACE_20260822
#
# READ-ONLY diagnostic:
# temporal structure of CFG semantic residual
#
# g = v_cond - v_uncond
# q = D_T g
#
# No modification to model output or sampler state.

def _velo_cfgsem_trace(
    transformer,
    step,
    residual,
):
    import os
    import math

    if os.environ.get(
        "VELO_CFGSEM_TRACE_ENABLE",
        "0",
    ) != "1":
        return

    if residual.ndim != 5:
        return

    x = residual.detach().float()

    if int(step) == 0:
        transformer._velo_cfgsem_prev_map = None

    eps = 1e-12

    # --------------------------------------------------------
    # Temporal semantic residual:
    #
    # D_T (v_cond - v_uncond)
    # --------------------------------------------------------

    dt = (
        x[:, :, 1:]
        - x[:, :, :-1]
    )

    residual_rms = (
        x.square()
        .mean()
        .sqrt()
        .clamp_min(eps)
    )

    temporal_rms = (
        dt.square()
        .mean()
        .sqrt()
    )

    temporal_ratio = (
        temporal_rms
        / residual_rms
    )

    # --------------------------------------------------------
    # Spatial semantic-motion energy map.
    #
    # Average over channel + video-frame-difference dims.
    # Result: [B,H,W]
    # --------------------------------------------------------

    energy = (
        dt.square()
        .mean(dim=(1, 2))
    )

    flat = energy.flatten(1)

    total = (
        flat.sum(dim=1)
        .clamp_min(eps)
    )

    n = flat.shape[1]

    def top_share(frac):
        k = max(
            1,
            int(round(frac * n)),
        )

        vals = torch.topk(
            flat,
            k=k,
            dim=1,
        ).values

        return (
            vals.sum(dim=1)
            / total
        ).mean()

    top01 = top_share(0.01)
    top05 = top_share(0.05)
    top10 = top_share(0.10)
    top20 = top_share(0.20)

    # --------------------------------------------------------
    # Normalized spatial entropy.
    #
    # 1.0 = uniform map
    # lower = more spatially concentrated
    # --------------------------------------------------------

    prob = (
        flat
        / total.unsqueeze(1)
    ).clamp_min(eps)

    entropy = (
        -(
            prob
            * prob.log()
        ).sum(dim=1)
        / math.log(max(n, 2))
    ).mean()

    # Effective fraction of spatial support.
    #
    # 1.0 = uniform over full frame
    # small = concentrated support
    raw_H = -(
        prob * prob.log()
    ).sum(dim=1)

    effective_area = (
        raw_H.exp()
        / float(n)
    ).mean()

    mean_energy = (
        flat.mean(dim=1)
        .clamp_min(eps)
    )

    peak_mean = (
        flat.max(dim=1).values
        / mean_energy
    ).mean()

    spatial_cv = (
        flat.std(dim=1)
        / mean_energy
    ).mean()

    # --------------------------------------------------------
    # Cross-anchor stability of the semantic-motion map.
    #
    # High cosine + high concentration is what we need
    # if this is ever going to be a useful localization mask.
    # --------------------------------------------------------

    norm = (
        torch.linalg.vector_norm(
            flat,
            dim=1,
        )
        .clamp_min(eps)
    )

    fmap = (
        flat
        / norm.unsqueeze(1)
    )

    prev = getattr(
        transformer,
        "_velo_cfgsem_prev_map",
        None,
    )

    if prev is None:
        stability = float("nan")
    else:
        stability = (
            (fmap * prev).sum(dim=1)
            .clamp(-1.0, 1.0)
            .mean()
            .item()
        )

    transformer._velo_cfgsem_prev_map = (
        fmap.detach()
    )

    print(
        "[WAN_CFGSEM_TRACE] "
        f"step={int(step)} "
        f"tratio={float(temporal_ratio):.8f} "
        f"top01={float(top01):.8f} "
        f"top05={float(top05):.8f} "
        f"top10={float(top10):.8f} "
        f"top20={float(top20):.8f} "
        f"entropy={float(entropy):.8f} "
        f"effarea={float(effective_area):.8f} "
        f"peakmean={float(peak_mean):.8f} "
        f"spatialcv={float(spatial_cv):.8f} "
        f"stability={stability:.8f}"
    )



# VELO_SEMEM_LOC_20260822
#
# Early Semantic-Emergence Localization.
#
# Uses ONLY real startup CFG outputs.
# Does not add NFE.
# Does not change total TMR correction norm.


def _velo_semem_on():
    import os
    return (
        os.environ.get(
            "VELO_SEMEM_ENABLE","0"
        )=="1"
    )


def _velo_semem_record(
    transformer,
    step,
    cfg_residual,
):
    if not _velo_semem_on():
        return

    if cfg_residual.ndim != 5:
        return

    x=cfg_residual.detach().float()

    dt=(
        x[:,:,1:]
        - x[:,:,:-1]
    )

    # [B,H,W]
    e=(
        dt.square()
        .mean(dim=(1,2))
    )

    flat=e.flatten(1)

    eps=1e-8

    # mean-normalized energy map
    normed=(
        e
        / e.mean(
            dim=(1,2),
            keepdim=True,
        ).clamp_min(eps)
    )

    if int(step)==0:
        transformer._velo_semem_e0=(
            normed.detach()
        )

        transformer._velo_semem_mask=None
        transformer._velo_semem_novelty=0.0
        transformer._velo_semem_print=0
        return

    if int(step)!=1:
        return

    e0=getattr(
        transformer,
        "_velo_semem_e0",
        None,
    )

    if e0 is None:
        return

    a=e0.flatten(1)
    b=normed.flatten(1)

    an=torch.linalg.vector_norm(
        a,dim=1
    ).clamp_min(eps)

    bn=torch.linalg.vector_norm(
        b,dim=1
    ).clamp_min(eps)

    cos=(
        (a*b).sum(dim=1)
        /(an*bn)
    ).clamp(-1,1)

    novelty=(
        1.0-cos
    ).mean()

    # Newly emerging semantic-motion regions.
    delta=torch.relu(
        normed-e0
    )

    dm=delta.mean(
        dim=(1,2),
        keepdim=True,
    )

    mask=torch.where(
        dm > eps,
        delta/dm.clamp_min(eps),
        torch.ones_like(delta),
    )

    # Prevent pathological tiny hotspots.
    mask=mask.clamp(
        0.25,
        4.0,
    )

    # Re-normalize spatial mean to 1.
    mask=(
        mask
        / mask.mean(
            dim=(1,2),
            keepdim=True,
        ).clamp_min(eps)
    )

    transformer._velo_semem_mask=(
        mask.detach()
    )

    transformer._velo_semem_novelty=(
        float(novelty.item())
    )

    print(
        "[WAN_SEMEM_INIT] "
        f"step={int(step)} "
        f"cos={float(cos.mean()):.6f} "
        f"novelty={float(novelty):.6f} "
        f"mask_max={float(mask.max()):.4f} "
        f"mask_min={float(mask.min()):.4f}"
    )


def _velo_semem_apply(
    transformer,
    base,
    after,
):
    import os

    if not _velo_semem_on():
        return after

    mask=getattr(
        transformer,
        "_velo_semem_mask",
        None,
    )

    if mask is None:
        return after

    novelty=float(
        getattr(
            transformer,
            "_velo_semem_novelty",
            0.0,
        )
    )

    gain=float(
        os.environ.get(
            "VELO_SEMEM_GAIN",
            "1.0",
        )
    )

    gate=max(
        0.0,
        min(
            1.0,
            gain*novelty,
        ),
    )

    b=base.float()
    a=after.float()

    corr=a-b

    eps=1e-8

    # Original TMR correction norm.
    cf=corr.flatten(1)

    cn=torch.linalg.vector_norm(
        cf,
        dim=1,
    ).clamp_min(eps)

    # Spatial localization only.
    m=mask.to(
        device=corr.device,
        dtype=corr.dtype,
    )

    m=m[:,None,None,:,:]

    local=corr*m

    lf=local.flatten(1)

    ln=torch.linalg.vector_norm(
        lf,
        dim=1,
    ).clamp_min(eps)

    # Exact norm preservation for localized branch.
    scale=cn/ln

    sv=scale

    while sv.ndim<local.ndim:
        sv=sv.unsqueeze(-1)

    local=local*sv

    # Continuous emergence gate:
    # truck ~0.05
    # articulated bending ~0.60
    mixed=(
        (1.0-gate)*corr
        + gate*local
    )

    # Preserve total original TMR correction norm AGAIN
    # after interpolation.
    mn=torch.linalg.vector_norm(
        mixed.flatten(1),
        dim=1,
    ).clamp_min(eps)

    scale2=cn/mn

    sv2=scale2

    while sv2.ndim<mixed.ndim:
        sv2=sv2.unsqueeze(-1)

    mixed=mixed*sv2

    out=b+mixed

    n=int(
        getattr(
            transformer,
            "_velo_semem_print",
            0,
        )
    )

    if n<32:
        finaln=torch.linalg.vector_norm(
            mixed.flatten(1),
            dim=1,
        )

        ratio=(
            finaln
            / cn
        ).mean()

        print(
            "[WAN_SEMEM] "
            f"gate={gate:.6f} "
            f"novelty={novelty:.6f} "
            f"norm_ratio={float(ratio):.6f}"
        )

    transformer._velo_semem_print=n+1

    return out.to(
        dtype=after.dtype
    )


# VELO_WAN_STATECONS_V1_20260820

def _velo_sc_on():
    import os
    return os.environ.get("VELO_STATECONS_ENABLE", "0") == "1"


def _velo_sc_sigma(scheduler, step):
    sigmas = scheduler.sigmas
    s = sigmas[int(step)]

    if torch.is_tensor(s):
        return float(s.detach().float().cpu().item())

    return float(s)


def _velo_sc_record(
    transformer,
    scheduler,
    step,
    latents,
    velocity,
):
    if not _velo_sc_on():
        return

    sigma = _velo_sc_sigma(scheduler, step)

    if sigma <= 1e-7:
        return

    x = latents.detach().to(torch.float32)

    v = velocity.detach().to(
        device=x.device,
        dtype=torch.float32,
    )

    # Flow parameterization:
    # x_sigma = x0 + sigma * v
    # => x0 = x_sigma - sigma * v
    x0 = (x - sigma * v).detach()

    hist = getattr(
        transformer,
        "_velo_statecons_x0_history",
        None,
    )

    if hist is None:
        hist = []
        transformer._velo_statecons_x0_history = hist

    hist.append((float(sigma), x0))

    # VELO_CAST_STATECONS_20260822
    # CAST needs three REAL clean-state checkpoints.
    _cast_keep = (
        3
        if __import__("os").environ.get(
            "VELO_CAST_ENABLE", "0"
        ) == "1"
        else 2
    )

    if len(hist) > _cast_keep:
        del hist[:-_cast_keep]

    transformer._velo_statecons_anchor_count = (
        int(
            getattr(
                transformer,
                "_velo_statecons_anchor_count",
                0,
            )
        )
        + 1
    )


def _velo_sc_correct(
    transformer,
    scheduler,
    step,
    latents,
    velocity,
):
    if not _velo_sc_on():
        return velocity

    hist = getattr(
        transformer,
        "_velo_statecons_x0_history",
        None,
    )

    if not hist:
        return velocity

    import os

    mode = os.environ.get(
        "VELO_STATECONS_MODE",
        "linear",
    ).lower()

    strength = float(
        os.environ.get(
            "VELO_STATECONS_STRENGTH",
            "0.35",
        )
    )

    clip_ratio = float(
        os.environ.get(
            "VELO_STATECONS_CLIP",
            "0.05",
        )
    )

    sigma = _velo_sc_sigma(scheduler, step)

    if sigma <= 1e-7:
        return velocity

    s1, x1 = hist[-1]
    target = x1

    # ========================================================
    # CAST-StateCons
    #
    # Three REAL-anchor clean-state trajectory:
    #
    #   d01  = (x1-x0)/(s1-s0)
    #   d12  = (x2-x1)/(s2-s1)
    #
    # Newton second-order continuation:
    #
    #   x(s) = x2
    #        + (s-s2)d12
    #        + beta (s-s2)(s-s1)d012
    #
    # beta is determined by agreement between the two
    # observed REAL-anchor trajectory slopes.
    #
    # No temporal/VBench/prompt-specific signal is used.
    # ========================================================

    _cast_on = (
        os.environ.get(
            "VELO_CAST_ENABLE", "0"
        ) == "1"
    )

    _cast_mode = os.environ.get(
        "VELO_CAST_MODE",
        "adaptive",
    ).lower()

    if (
        mode == "linear"
        and _cast_on
        and len(hist) >= 3
    ):
        _ca_s0, _ca_x0 = hist[-3]
        _ca_s1, _ca_x1 = hist[-2]
        _ca_s2, _ca_x2 = hist[-1]

        _ca_ds01 = float(_ca_s1 - _ca_s0)
        _ca_ds12 = float(_ca_s2 - _ca_s1)
        _ca_span = float(_ca_s2 - _ca_s0)

        if (
            abs(_ca_ds01) > 1e-8
            and abs(_ca_ds12) > 1e-8
            and abs(_ca_span) > 1e-8
        ):
            _ca_d01 = (
                (_ca_x1 - _ca_x0)
                / _ca_ds01
            )

            _ca_d12 = (
                (_ca_x2 - _ca_x1)
                / _ca_ds12
            )

            # Second divided difference.
            _ca_d012 = (
                (_ca_d12 - _ca_d01)
                / _ca_span
            )

            _ca_dt = float(
                sigma - _ca_s2
            )

            _ca_linear = (
                _ca_x2
                + _ca_dt * _ca_d12
            )

            _ca_quad = (
                _ca_dt
                * float(sigma - _ca_s1)
                * _ca_d012
            )

            # ------------------------------------------------
            # Curvature reliability.
            #
            # Use only the geometry of REAL-anchor x0 slopes.
            # If consecutive slopes disagree in direction,
            # automatically fall back toward linear StateCons.
            # ------------------------------------------------

            _ca_a = _ca_d01.flatten(1)
            _ca_b = _ca_d12.flatten(1)

            _ca_an = torch.linalg.vector_norm(
                _ca_a,
                dim=1,
            ).clamp_min(1e-8)

            _ca_bn = torch.linalg.vector_norm(
                _ca_b,
                dim=1,
            ).clamp_min(1e-8)

            _ca_cos = (
                (_ca_a * _ca_b).sum(dim=1)
                / (_ca_an * _ca_bn)
            ).clamp(-1.0, 1.0)

            if _cast_mode == "full":
                _ca_beta = torch.ones_like(
                    _ca_cos
                )
            elif _cast_mode == "adaptive":
                _ca_beta = torch.clamp(
                    _ca_cos,
                    min=0.0,
                    max=1.0,
                )
            else:
                raise ValueError(
                    f"bad VELO_CAST_MODE="
                    f"{_cast_mode}"
                )

            _ca_beta_view = _ca_beta

            while (
                _ca_beta_view.ndim
                < _ca_quad.ndim
            ):
                _ca_beta_view = (
                    _ca_beta_view.unsqueeze(-1)
                )

            target = (
                _ca_linear
                + _ca_beta_view * _ca_quad
            )

            # Telemetry only.
            _ca_lin_norm = (
                (_ca_linear - _ca_x2)
                .flatten(1)
                .norm(dim=1)
                .clamp_min(1e-8)
            )

            _ca_quad_norm = (
                _ca_quad
                .flatten(1)
                .norm(dim=1)
            )

            _ca_qratio = (
                _ca_quad_norm
                / _ca_lin_norm
            )

            _ca_n = int(
                getattr(
                    transformer,
                    "_velo_cast_print_count",
                    0,
                )
            )

            if _ca_n < 16:
                print(
                    "[WAN_CAST] "
                    f"step={int(step)} "
                    f"mode={_cast_mode} "
                    f"sigma={float(sigma):.6f} "
                    f"cos={float(_ca_cos.mean()):.6f} "
                    f"beta={float(_ca_beta.mean()):.6f} "
                    f"qratio={float(_ca_qratio.mean()):.6f}"
                )

            transformer._velo_cast_print_count = (
                _ca_n + 1
            )

    # Standard two-anchor StateCons fallback.
    elif mode == "linear" and len(hist) >= 2:
        s0, x0 = hist[-2]

        denom = float(s1 - s0)

        if abs(denom) > 1e-8:
            k = float(sigma - s1) / denom
            target = x1 + k * (x1 - x0)

    base = velocity.to(torch.float32)
    x = latents.to(torch.float32)

    v_state = (
        x
        - target.to(
            device=x.device,
            dtype=torch.float32,
        )
    ) / max(float(sigma), 1e-7)

    # VELO_TCTR_CONTEXT_20260822
    if os.environ.get("VELO_TCTR_ENABLE", "0") == "1":
        transformer._velo_tctr_ctx = {
            "sigma": float(sigma),
            "target": target.detach().to(
                device=x.device,
                dtype=torch.float32,
            ),
        }

    # VELO_HASC_20260822
    #
    # Horizon-Adaptive StateCons.
    #
    # Baseline StateCons:
    #   lambda0 = strength * (1-sigma)
    #
    # HASC:
    #   kappa_h = (1-lambda0) * exp(-a * max(h-1, 0))
    #   lambda_h = 1-kappa_h
    #
    # Therefore:
    #   h=1 -> EXACT original StateCons-v1
    #   a=0 -> EXACT original StateCons-v1 for every horizon
    #
    # Disabled by default.
    import math as _velo_hasc_math

    _hasc_env = os.environ
    _hasc_on = (
        _hasc_env.get("VELO_HASC_ENABLE", "0") == "1"
    )
    _hasc_trace = (
        _hasc_env.get("VELO_HASC_TRACE", "0") == "1"
    )

    _hasc_lambda0 = (
        strength
        * max(
            0.0,
            min(1.0, 1.0 - float(sigma)),
        )
    )

    _hasc_h = 1
    _hasc_a = float(
        _hasc_env.get("VELO_HASC_A", "0.0")
    )

    if _hasc_on or _hasc_trace:
        _hasc_steps = getattr(
            transformer,
            "velocity_skip_actual_steps",
            None,
        )

        if _hasc_steps is not None:
            _hasc_prev = [
                int(x)
                for x in list(_hasc_steps)
                if int(x) < int(step)
            ]
            if _hasc_prev:
                _hasc_h = max(
                    1,
                    int(step) - max(_hasc_prev),
                )

    if _hasc_on:
        _hasc_kappa = (
            max(0.0, min(1.0, 1.0 - _hasc_lambda0))
            * _velo_hasc_math.exp(
                -_hasc_a
                * max(float(_hasc_h) - 1.0, 0.0)
            )
        )

        _hasc_lambda = max(
            0.0,
            min(1.0, 1.0 - _hasc_kappa),
        )
    else:
        _hasc_kappa = 1.0 - _hasc_lambda0
        _hasc_lambda = _hasc_lambda0

    delta = (
        _hasc_lambda
        * (v_state - base)
    )

    # relative correction clipping
    if clip_ratio > 0:
        base_norm = base.norm(p=2).clamp_min(1e-8)
        delta_norm = delta.norm(p=2)

        rel = delta_norm / base_norm

        scale = torch.clamp(
            torch.as_tensor(
                clip_ratio,
                device=delta.device,
                dtype=delta.dtype,
            )
            / rel.clamp_min(1e-8),
            max=1.0,
        )

        delta = delta * scale

    # VELO_HASC_TRACE_20260822
    if _hasc_trace:
        try:
            _hasc_raw_rel = float(rel.detach().cpu().item())
        except Exception:
            _hasc_raw_rel = float("nan")

        try:
            _hasc_clip_scale = float(
                scale.detach().cpu().item()
            )
        except Exception:
            _hasc_clip_scale = float("nan")

        print(
            "[WAN_HASC_TRACE] "
            f"step={int(step)} "
            f"h={int(_hasc_h)} "
            f"sigma={float(sigma):.6f} "
            f"lambda0={float(_hasc_lambda0):.6f} "
            f"lambda={float(_hasc_lambda):.6f} "
            f"kappa={float(_hasc_kappa):.6f} "
            f"raw_rel={_hasc_raw_rel:.6f} "
            f"clip={float(clip_ratio):.6f} "
            f"clip_scale={_hasc_clip_scale:.6f}"
        )

    # VELO_WAN_STATECONS_CGAB_20260824
    # Same confidence-adaptive StateCons gain as Hunyuan CGA-B.
    # Default-off; modifies ONLY the StateCons correction delta.
    if os.environ.get("VELO_STATECONS_CGA_ENABLE", "0") == "1":
        _cga_base_norm = (
            torch.linalg.vector_norm(base.flatten(1), dim=1)
            .clamp_min(1e-8).mean()
        )
        _cga_delta_norm = (
            torch.linalg.vector_norm(delta.flatten(1), dim=1).mean()
        )
        _cga_rel = float(
            (_cga_delta_norm / _cga_base_norm).detach().float().cpu()
        )

        _cga_rel_frac = min(
            max(_cga_rel / max(float(clip_ratio), 1e-8), 0.0),
            1.0,
        )

        _steps = sorted(
            int(x) for x in (
                getattr(transformer, "velocity_skip_actual_steps", None) or []
            )
        )
        _prev = [x for x in _steps if x < int(step)]
        _next = [x for x in _steps if x > int(step)]

        if _prev:
            _p = _prev[-1]
            _gap = int(step) - _p
        else:
            _p = int(step)
            _gap = 0

        if _next:
            _interval = max(_next[0] - _p, 1)
            _phase = min(max(float(_gap) / float(_interval), 0.0), 1.0)
        else:
            _phase = min(float(_gap) / 4.0, 1.0)

        _boost = float(os.environ.get("VELO_CGA_BOOST", "0.45"))
        _drop = float(os.environ.get("VELO_CGA_DROP", "0.35"))
        _min = float(os.environ.get("VELO_CGA_MIN_GAIN", "0.65"))
        _max = float(os.environ.get("VELO_CGA_MAX_GAIN", "1.40"))

        _conf = 1.0 - _cga_rel_frac
        _risk = _phase * _cga_rel_frac

        _gain = 1.0 + _boost * _conf - _drop * _risk
        _gain = min(max(_gain, _min), _max)

        delta = delta * _gain

        _max_rel = float(os.environ.get("VELO_CGA_MAX_REL", "0.065"))
        _new_norm = (
            torch.linalg.vector_norm(delta.flatten(1), dim=1).mean()
        )
        _new_rel = _new_norm / _cga_base_norm

        if float(_new_rel.detach().float().cpu()) > _max_rel:
            delta = delta * (
                _max_rel / _new_rel.clamp_min(1e-8)
            )

        if os.environ.get("VELO_CGA_TRACE", "0") == "1":
            print(
                "[WAN_CGA]"
                f" step={int(step)}"
                f" rel={_cga_rel:.6f}"
                f" phase={_phase:.3f}"
                f" gain={_gain:.4f}"
            )

    old = int(
        getattr(
            transformer,
            "_velo_statecons_apply_count",
            0,
        )
    )

    transformer._velo_statecons_apply_count = old + 1

    if old == 0:
        print(
            "[WAN_STATECONS] ACTIVE "
            f"mode={mode} "
            f"sigma={sigma:.6f} "
            f"strength={strength} "
            f"clip={clip_ratio}"
        )

    return (base + delta).to(
        dtype=velocity.dtype
    )


@torch.no_grad()
def our_wan_call(
    self,
    prompt: Union[str, List[str]] = None,
    negative_prompt: Union[str, List[str]] = None,
    height: int = 480,
    width: int = 832,
    num_frames: int = 81,
    num_inference_steps: int = 50,
    guidance_scale: float = 5.0,
    num_videos_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.Tensor] = None,
    prompt_embeds: Optional[torch.Tensor] = None,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    output_type: Optional[str] = "np",
    return_dict: bool = True,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end: Optional[
        Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
    ] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    max_sequence_length: int = 512,
):
    r"""
    The call function to the pipeline for generation.

    Args:
        prompt (`str` or `List[str]`, *optional*):
            The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
            instead.
        height (`int`, defaults to `480`):
            The height in pixels of the generated image.
        width (`int`, defaults to `832`):
            The width in pixels of the generated image.
        num_frames (`int`, defaults to `81`):
            The number of frames in the generated video.
        num_inference_steps (`int`, defaults to `50`):
            The number of denoising steps. More denoising steps usually lead to a higher quality image at the
            expense of slower inference.
        guidance_scale (`float`, defaults to `5.0`):
            Guidance scale as defined in [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
            `guidance_scale` is defined as `w` of equation 2. of [Imagen
            Paper](https://arxiv.org/pdf/2205.11487.pdf). Guidance scale is enabled by setting `guidance_scale >
            1`. Higher guidance scale encourages to generate images that are closely linked to the text `prompt`,
            usually at the expense of lower image quality.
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
        output_type (`str`, *optional*, defaults to `"pil"`):
            The output format of the generated image. Choose between `PIL.Image` or `np.array`.
        return_dict (`bool`, *optional*, defaults to `True`):
            Whether or not to return a [`WanPipelineOutput`] instead of a plain tuple.
        attention_kwargs (`dict`, *optional*):
            A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
            `self.processor` in
            [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
        callback_on_step_end (`Callable`, `PipelineCallback`, `MultiPipelineCallbacks`, *optional*):
            A function or a subclass of `PipelineCallback` or `MultiPipelineCallbacks` that is called at the end of
            each denoising step during the inference. with the following arguments: `callback_on_step_end(self:
            DiffusionPipeline, step: int, timestep: int, callback_kwargs: Dict)`. `callback_kwargs` will include a
            list of all tensors as specified by `callback_on_step_end_tensor_inputs`.
        callback_on_step_end_tensor_inputs (`List`, *optional*):
            The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
            will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
            `._callback_tensor_inputs` attribute of your pipeline class.
        autocast_dtype (`torch.dtype`, *optional*, defaults to `torch.bfloat16`):
            The dtype to use for the torch.amp.autocast.

    Examples:

    Returns:
        [`~WanPipelineOutput`] or `tuple`:
            If `return_dict` is `True`, [`WanPipelineOutput`] is returned, otherwise a `tuple` is returned where
            the first element is a list with the generated images and the second element is a list of `bool`s
            indicating whether the corresponding generated image contains "not-safe-for-work" (nsfw) content.
    """

    if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
        callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

    # 1. Check inputs. Raise error if not correct
    self.check_inputs(
        prompt,
        negative_prompt,
        height,
        width,
        prompt_embeds,
        negative_prompt_embeds,
        callback_on_step_end_tensor_inputs,
    )

    if num_frames % self.vae_scale_factor_temporal != 1:
        logger.warning(
            f"`num_frames - 1` has to be divisible by {self.vae_scale_factor_temporal}. Rounding to the nearest number."
        )
        num_frames = num_frames // self.vae_scale_factor_temporal * self.vae_scale_factor_temporal + 1
    num_frames = max(num_frames, 1)

    self._guidance_scale = guidance_scale
    self._attention_kwargs = attention_kwargs
    self._current_timestep = None
    self._interrupt = False
    self.transformer._velo_statecons_x0_history = []
    self.transformer._velo_statecons_anchor_count = 0
    self.transformer._velo_statecons_apply_count = 0
    # VELO_AMTG_RESET_20260822
    self.transformer._velo_amtg_history = []
    self.transformer._velo_amtg_apply_count = 0


    device = self._execution_device

    # VELO_NARROW_RAVR_RESET_20260824
    if (
        __import__("os").environ.get(
            "VELO_NARROW_RAVR_ENABLE",
            "0",
        )=="1"
    ):
        _velo_narrow_ravr_reset(
            self.transformer
        )

    # 2. Define call parameters
    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    # 3. Encode input prompt
    prompt_embeds, negative_prompt_embeds = self.encode_prompt(
        prompt=prompt,
        negative_prompt=negative_prompt,
        do_classifier_free_guidance=self.do_classifier_free_guidance,
        num_videos_per_prompt=num_videos_per_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        max_sequence_length=max_sequence_length,
        device=device,
    )

    transformer_dtype = self.transformer.dtype
    prompt_embeds = prompt_embeds.to(transformer_dtype)
    if negative_prompt_embeds is not None:
        negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

    # 4. Prepare timesteps
    self.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = self.scheduler.timesteps

    velocity_skip_enabled = bool(
        getattr(self.transformer, "velocity_skip_enabled", False)
    )
    scheduler_coords = [
        float(i) / float(max(len(timesteps) - 1, 1))
        for i in range(len(timesteps))
    ]
    resolved_velocity_steps = list(range(len(timesteps)))
    coordinate_source = "index"
    if velocity_skip_enabled:
        _reset_velocity_skip_runtime(self.transformer)
        (
            scheduler_coords,
            resolved_velocity_steps,
            coordinate_source,
        ) = prepare_velocity_schedule(
            self.transformer,
            self.scheduler,
            timesteps,
        )
        print(
            "[VeloForesight] scheduler coordinate="
            f"{coordinate_source}; anchors={resolved_velocity_steps}"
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

    # 6. Denoising loop
    num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
    self._num_timesteps = len(timesteps)

    temp_dict = {}
    temp_dict_uncond = {}

    with self.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            if self.interrupt:
                continue

            self._current_timestep = t
            scheduler_coord = float(scheduler_coords[int(i)])

            # VELO_NARROW_RAVR_ROUTE_POINT_20260824
            if (
                int(i)==6
                and __import__("os").environ.get(
                    "VELO_NARROW_RAVR_ENABLE",
                    "0",
                )=="1"
            ):
                _velo_narrow_ravr_decide(
                    self.transformer
                )

                # Keep final strict-NFE audit aligned with
                # the per-sample online route.
                resolved_velocity_steps=sorted(
                    int(x)
                    for x in
                    self.transformer.velocity_skip_actual_steps
                )

            velocity_actual_steps = getattr(
                self.transformer, "velocity_skip_actual_steps", None
            )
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
                    coord=(
                            None
                            if str(
                                getattr(
                                    self.transformer,
                                    "velocity_skip_time_parameterization",
                                    "scheduler",
                                )
                            ).lower() == "step"
                            else scheduler_coord
                        ),
                )
                # VELO_HTR_APPLY_20260823
                noise_pred = _velo_htr_predict(
                    self.transformer,
                    noise_pred,
                    int(i),
                    scheduler_coord,
                    t.expand(latents.shape[0]),
                    latents,
                    float(guidance_scale),
                    bool(self.do_classifier_free_guidance),
                )

                # VELO_HTS_APPLY_20260823
                noise_pred = _velo_hts_apply(
                    self.transformer,
                    noise_pred,
                    int(i),
                    t.expand(latents.shape[0]),
                    latents,
                    float(guidance_scale),
                    bool(self.do_classifier_free_guidance),
                )

                # VELO_GDSCCV_V2_SKIP_HOOK
                if (
                    self.do_classifier_free_guidance
                    and _velo_gds_enabled()
                ):
                    _gds_coord = (
                        float(i)
                        if str(
                            getattr(
                                self.transformer,
                                "velocity_skip_time_parameterization",
                                "scheduler",
                            )
                        ).lower() == "step"
                        else float(scheduler_coord)
                    )

                    noise_pred = _velo_gds_fuse(
                        self.transformer,
                        noise_pred,
                        int(i),
                        _gds_coord,
                        guidance_scale,
                    )

                # VELO_AVTEST_SKIP_HOOK_20260822
                if _velo_avtest_on():
                    noise_pred = _velo_avtest_apply(
                        self.transformer,
                        self.scheduler,
                        int(i),
                        noise_pred,
                    )

                cond_actual_forward = False
                uncond_actual_forward = False
            else:
                latent_model_input = latents.to(transformer_dtype)
                timestep = t.expand(latents.shape[0])

                noise_pred, temp_dict = self.transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                    temp_dict=temp_dict,
                    is_uncond=False,
                    step_index=int(i),
                    scheduler_coord=scheduler_coord,
                )
                cond_noise_pred = noise_pred
                cond_actual_forward = bool(getattr(self.transformer, "last_actual_forward_cond", True))

                if self.do_classifier_free_guidance:
                    noise_uncond, temp_dict_uncond = self.transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        encoder_hidden_states=negative_prompt_embeds,
                        attention_kwargs=attention_kwargs,
                        return_dict=False,
                        temp_dict=temp_dict_uncond,
                        is_uncond=True,
                        step_index=int(i),
                        scheduler_coord=scheduler_coord,
                    )
                    uncond_actual_forward = bool(getattr(self.transformer, "last_actual_forward_uncond", True))
                    anchor_steps = getattr(self.transformer, "guidance_residual_anchor_steps", None)
                    if anchor_steps is not None:
                        cache = getattr(self.transformer, "guidance_residual_cache", None)
                        if cache is None:
                            cache = {"cache": {}}
                            self.transformer.guidance_residual_cache = cache
                        residual_current = cond_noise_pred - noise_uncond
                        current_residual = {"activated_steps": [int(i)], "step": int(i)}
                        if cond_actual_forward and uncond_actual_forward:
                            step_derivative_approximation_for_key(
                                cache_dic=cache,
                                current=current_residual,
                                feature=residual_current.detach(),
                                cache_key="guidance_residual_forecaster",
                            )
                        elif (
                            int(i) in anchor_steps
                            and uncond_actual_forward
                            and "guidance_residual_forecaster" in cache.get("cache", {})
                        ):
                            pred_residual = step_taylor_formula_for_key(
                                cache_dic=cache,
                                current={"step": int(i)},
                                cache_key="guidance_residual_forecaster",
                            ).to(noise_uncond.dtype)
                            anchored_cond = noise_uncond + pred_residual
                            gain_value = getattr(self.transformer, "guidance_residual_anchor_gain", None)
                            gain = 1.0 if gain_value is None else float(gain_value)
                            delta = anchored_cond.float() - cond_noise_pred.float()
                            clip_ratio = float(getattr(self.transformer, "guidance_residual_anchor_clip_ratio", 0.0) or 0.0)
                            if clip_ratio > 0.0 and gain > 0.0:
                                denom = cond_noise_pred.float().norm().clamp_min(1e-6)
                                rel = delta.norm() / denom
                                max_rel = clip_ratio / gain
                                if rel > max_rel:
                                    delta = delta * (max_rel / rel)
                            cond_noise_pred = (cond_noise_pred.float() + gain * delta).to(cond_noise_pred.dtype)
                            trace = getattr(self.transformer, "guidance_residual_anchor_steps_taken", None)
                            if trace is None:
                                trace = []
                                self.transformer.guidance_residual_anchor_steps_taken = trace
                            trace.append(int(i))
                    # VELO_GDSCCV_V2_REAL_HOOK
                    if _velo_gds_enabled():
                        _gds_coord = (
                            float(i)
                            if str(
                                getattr(
                                    self.transformer,
                                    "velocity_skip_time_parameterization",
                                    "scheduler",
                                )
                            ).lower() == "step"
                            else float(scheduler_coord)
                        )

                        _velo_gds_calibrate(
                            self.transformer,
                            noise_uncond,
                            cond_noise_pred,
                            int(i),
                            _gds_coord,
                        )

                    noise_pred = noise_uncond + guidance_scale * (cond_noise_pred - noise_uncond)
                    # VELO_CFGSEM_TRACE_REAL_HOOK
                    if (
                        __import__("os").environ.get(
                            "VELO_CFGSEM_TRACE_ENABLE",
                            "0",
                        ) == "1"
                        and cond_actual_forward
                        and uncond_actual_forward
                    ):
                        _velo_cfgsem_trace(
                            self.transformer,
                            int(i),
                            (
                                cond_noise_pred
                                - noise_uncond
                            ),
                        )

                else:
                    uncond_actual_forward = True

                latent_feedback_actual = bool(cond_actual_forward and (not self.do_classifier_free_guidance or uncond_actual_forward))
                # VELO_SEMEM_REAL_HOOK
                if (
                    _velo_semem_on()
                    and cond_actual_forward
                    and uncond_actual_forward
                ):
                    _velo_semem_record(
                        self.transformer,
                        int(i),
                        (
                            cond_noise_pred
                            - noise_uncond
                        ),
                    )

                noise_pred = _latent_feedback_apply(self.transformer, noise_pred, int(i), latent_feedback_actual)
                if velocity_skip_enabled and latent_feedback_actual:
                    # VELO_AVTEST_REAL_HOOK_20260822
                    _velo_avtest_record(
                        self.transformer,
                        self.scheduler,
                        int(i),
                        latents,
                        noise_pred,
                    )

                    # VELO_ATJP_V2_REAL_HOOK
                    if _velo_atjp_on():
                        _atjp_coord = (
                            float(i)
                            if str(
                                getattr(
                                    self.transformer,
                                    "velocity_skip_time_parameterization",
                                    "scheduler",
                                )
                            ).lower() == "step"
                            else float(scheduler_coord)
                        )

                        _velo_atjp_record(
                            self.transformer,
                            int(i),
                            _atjp_coord,
                            noise_pred,
                        )

                    _velocity_skip_calibrate(
                        self.transformer,
                        noise_pred,
                        int(i),
                        coord=(
                            None
                            if str(
                                getattr(
                                    self.transformer,
                                    "velocity_skip_time_parameterization",
                                    "scheduler",
                                )
                            ).lower() == "step"
                            else scheduler_coord
                        ),
                    )

            if velocity_do_skip and bool(getattr(self.transformer, "latent_feedback_enabled", False)):
                # Velocity-skip owns skipped-step correction; latent feedback is calibrated only on true model calls.
                pass
            elif not velocity_do_skip:
                pass

            # VELO_HTR_REAL_RECORD_20260823
            if not velocity_do_skip:
                _velo_htr_record_real(
                    self.transformer,
                    noise_pred,
                    int(i),
                    scheduler_coord,
                    t.expand(latents.shape[0]),
                    latents,
                    float(guidance_scale),
                    bool(self.do_classifier_free_guidance),
                )

            # compute the previous noisy sample x_t -> x_t-1
            # VELO_WAN_STATECONS_APPLY_20260820

            # VELO_VASHRINK_20260823
            #
            # Horizon-dependent shrinkage of the direct SCCV velocity
            # toward the LAST REAL model-call velocity anchor:
            #
            #   v_safe = v_anchor + kappa(h)*(v_sccv-v_anchor)
            #   kappa(h) = exp(-a*max(h-1,0))
            #
            # h=1 is exactly SCCV.
            # a=0 is exactly SCCV at every horizon.
            # Default OFF. No extra model call / NFE.
            _velo_vas_env = __import__("os").environ
            _velo_vas_on = (
                _velo_vas_env.get(
                    "VELO_VASHRINK_ENABLE","0"
                ) == "1"
            )
            _velo_vas_trace = (
                _velo_vas_env.get(
                    "VELO_VASHRINK_TRACE","0"
                ) == "1"
            )

            if (
                velocity_do_skip
                and (_velo_vas_on or _velo_vas_trace)
            ):
                _velo_vas_state, _ = (
                    _velocity_skip_state(self.transformer)
                )
                _velo_vas_hist = (
                    _velo_vas_state.get("history", [])
                )

                if _velo_vas_hist:
                    (
                        _velo_vas_anchor_step,
                        _velo_vas_anchor_coord,
                        _velo_vas_anchor,
                    ) = _velocity_history_item(
                        _velo_vas_hist[-1]
                    )

                    _velo_vas_h = max(
                        int(i) -
                        int(_velo_vas_anchor_step),
                        1,
                    )

                    _velo_vas_a = float(
                        _velo_vas_env.get(
                            "VELO_VASHRINK_A",
                            "0.0",
                        )
                    )

                    _velo_vas_kappa = (
                        __import__("math").exp(
                            -max(_velo_vas_a,0.0)
                            * max(
                                float(_velo_vas_h)-1.0,
                                0.0,
                            )
                        )
                    )

                    _velo_vas_pred = (
                        noise_pred.float()
                    )
                    _velo_vas_anchor32 = (
                        _velo_vas_anchor
                        .to(
                            device=noise_pred.device,
                            dtype=torch.float32,
                        )
                    )

                    _velo_vas_diff = (
                        _velo_vas_pred
                        - _velo_vas_anchor32
                    )

                    if _velo_vas_on:
                        noise_pred = (
                            _velo_vas_anchor32
                            + _velo_vas_kappa
                            * _velo_vas_diff
                        ).to(noise_pred.dtype)

                    if _velo_vas_trace:
                        _velo_vas_den = (
                            _velo_vas_anchor32.norm()
                            .clamp_min(1e-6)
                        )
                        _velo_vas_rel0 = float(
                            (
                                _velo_vas_diff.norm()
                                / _velo_vas_den
                            ).detach().cpu()
                        )
                        _velo_vas_rel1 = (
                            _velo_vas_rel0
                            * _velo_vas_kappa
                            if _velo_vas_on
                            else _velo_vas_rel0
                        )

                        print(
                            "[WAN_VASHRINK] "
                            f"step={int(i)} "
                            f"anchor={int(_velo_vas_anchor_step)} "
                            f"h={int(_velo_vas_h)} "
                            f"a={_velo_vas_a:.4f} "
                            f"kappa={_velo_vas_kappa:.6f} "
                            f"rel_before={_velo_vas_rel0:.6f} "
                            f"rel_after={_velo_vas_rel1:.6f}"
                        )


            # VELO_SIAC_CAPTURE_20260822
            _velo_siac_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_SIAC_ENABLE", "0"
                ) == "1"
            ):
                _velo_siac_raw = noise_pred.detach().float()

            # VELO_PSTR_CAPTURE_20260822
            _velo_pstr_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_PSTR_ENABLE", "0"
                ) == "1"
            ):
                _velo_pstr_raw = noise_pred.detach().float()

            # VELO_SEGTMR_CAPTURE_20260822
            _velo_segtmr_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_SEGTMR_ENABLE", "0"
                ) == "1"
            ):
                _velo_segtmr_raw = noise_pred.detach().float()

            # VELO_TCTR_CAPTURE_20260822
            _velo_tctr_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_TCTR_ENABLE", "0"
                ) == "1"
            ):
                # Avoid stale context if StateCons exits early.
                self.transformer._velo_tctr_ctx = None
                _velo_tctr_raw = noise_pred.detach().float()

            # VELO_MP_STATECONS_CAPTURE_20260822
            # Save raw SCCV velocity before StateCons correction.
            _velo_mp_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_MP_STATECONS_ENABLE", "0"
                ) == "1"
            ):
                _velo_mp_raw = noise_pred.detach().float()

            # VELO_AMTG_CAPTURE_20260822
            _velo_amtg_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_AMTG_ENABLE", "0"
                ) == "1"
            ):
                _velo_amtg_raw = noise_pred.detach().float()

            # VELO_MWCR_CAPTURE_20260822
            # Raw SCCV velocity before StateCons.
            _velo_mwcr_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_MWCR_ENABLE", "0"
                ) == "1"
            ):
                _velo_mwcr_raw = noise_pred.detach().float()

            # VELO_AGTMR_CAPTURE_20260822
            # Save raw SCCV velocity before StateCons.
            _velo_agtmr_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_AGTMR_ENABLE", "0"
                ) == "1"
            ):
                _velo_agtmr_raw = noise_pred.detach().float()

            # VELO_STR_CAPTURE_20260822
            # Save raw SCCV before StateCons.
            _velo_str_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_STR_ENABLE", "0"
                ) == "1"
            ):
                _velo_str_raw = noise_pred.detach().float()

            # VELO_TMR_CAPTURE_20260822
            # Save raw SCCV velocity before StateCons.
            _velo_tmr_raw = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_TMR_ENABLE", "0"
                ) == "1"
            ):
                _velo_tmr_raw = noise_pred.detach().float()

            if velocity_do_skip:
                noise_pred = _velo_sc_correct(
                    self.transformer,
                    self.scheduler,
                    int(i),
                    latents,
                    noise_pred,
                )
            else:
                # On a real model call, save the clean-state anchor.
                # latent_feedback_actual is defined in this branch.
                if velocity_skip_enabled and latent_feedback_actual:
                    _velo_sc_record(
                        self.transformer,
                        self.scheduler,
                        int(i),
                        latents,
                        noise_pred,
                    )

            # VELO_MP_STATECONS_FINAL_20260822
            # Motion-Preserving StateCons.
            #
            # StateCons correction:
            #   delta = v_statecons - v_raw_sccv
            #
            # Split delta into temporal low/high-frequency components.
            # Keep low-frequency trajectory correction intact while
            # attenuating temporal high-frequency correction later in
            # sampling, preserving motion variation.
            if (
                velocity_do_skip
                and _velo_mp_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_MP_STATECONS_ENABLE", "0"
                ) == "1"
            ):
                import torch.nn.functional as _velo_mp_F

                _velo_mp_env = __import__("os").environ

                _velo_mp_after = noise_pred.float()
                _velo_mp_delta = _velo_mp_after - _velo_mp_raw

                # [B,C,T,H,W] temporal 3-tap smoothing.
                _velo_mp_pad = _velo_mp_F.pad(
                    _velo_mp_delta,
                    (0, 0, 0, 0, 1, 1),
                    mode="replicate",
                )
                _velo_mp_low = _velo_mp_F.avg_pool3d(
                    _velo_mp_pad,
                    kernel_size=(3, 1, 1),
                    stride=1,
                )
                _velo_mp_high = _velo_mp_delta - _velo_mp_low

                _velo_mp_eta_min = float(
                    _velo_mp_env.get(
                        "VELO_MP_STATECONS_ETA_MIN",
                        "0.25",
                    )
                )
                _velo_mp_eta_min = max(
                    0.0, min(1.0, _velo_mp_eta_min)
                )

                # Robust sampling phase:
                # phase=0 at first denoising step,
                # phase=1 at final denoising step.
                _velo_mp_phase = float(i) / max(
                    float(len(timesteps) - 1),
                    1.0,
                )

                # eta: 1 early -> eta_min late.
                _velo_mp_eta = (
                    1.0
                    - (1.0 - _velo_mp_eta_min)
                    * _velo_mp_phase
                )

                noise_pred = (
                    _velo_mp_raw
                    + _velo_mp_low
                    + _velo_mp_eta * _velo_mp_high
                ).to(noise_pred.dtype)

            # VELO_TMR_TRACE_20260822
            # Read-only capture immediately before ORIGINAL TMR.
            _velo_tmr_trace_pre = None
            if (
                velocity_do_skip
                and __import__("os").environ.get(
                    "VELO_TMR_TRACE_ENABLE", "0"
                ) == "1"
            ):
                _velo_tmr_trace_pre = (
                    noise_pred.detach().float()
                )

                        # VELO_SEMEM_PRE_TMR
            _velo_semem_pre=None

            if (
                velocity_do_skip
                and _velo_semem_on()
            ):
                _velo_semem_pre=(
                    noise_pred.detach()
                    .float()
                )

            # VELO_TMR_FINAL_20260822
            #
            # Motion-Gated Temporal Reinjection (MGTR/TMR)
            #
            # 1. Extract temporal high-frequency component from raw SCCV.
            # 2. Estimate current latent temporal motion.
            # 3. Reinjection is strongest in motion-rich samples and
            #    around the middle of denoising.
            # 4. Hard relative-norm clipping prevents excessive changes.
            if (
                velocity_do_skip
                and _velo_tmr_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_TMR_ENABLE", "0"
                ) == "1"
            ):
                import torch.nn.functional as _velo_tmr_F

                _velo_tmr_env = __import__("os").environ
                _velo_tmr_math = __import__("math")

                _velo_tmr_raw32 = _velo_tmr_raw.float()
                _velo_tmr_sc = noise_pred.float()

                # ------------------------------------------------------
                # Temporal high-pass of raw SCCV velocity
                # [B,C,T,H,W]
                # ------------------------------------------------------
                _velo_tmr_pad = _velo_tmr_F.pad(
                    _velo_tmr_raw32,
                    (0, 0, 0, 0, 1, 1),
                    mode="replicate",
                )

                _velo_tmr_low = _velo_tmr_F.avg_pool3d(
                    _velo_tmr_pad,
                    kernel_size=(3, 1, 1),
                    stride=1,
                )

                _velo_tmr_high = (
                    _velo_tmr_raw32 - _velo_tmr_low
                )

                # ------------------------------------------------------
                # Content-adaptive latent motion score
                #
                # RMS(frame difference) / RMS(latent)
                # ------------------------------------------------------
                _velo_tmr_lat = latents.float()

                if _velo_tmr_lat.shape[2] > 1:
                    _velo_tmr_dt = (
                        _velo_tmr_lat[:, :, 1:]
                        - _velo_tmr_lat[:, :, :-1]
                    )

                    _velo_tmr_motion = (
                        _velo_tmr_dt.square()
                        .mean()
                        .sqrt()
                        /
                        _velo_tmr_lat.square()
                        .mean()
                        .sqrt()
                        .clamp_min(1e-6)
                    )
                else:
                    _velo_tmr_motion = (
                        _velo_tmr_lat.new_tensor(0.0)
                    )

                _velo_tmr_tau = float(
                    _velo_tmr_env.get(
                        "VELO_TMR_TAU",
                        "0.02",
                    )
                )

                # Smooth motion gate in [0,1].
                _velo_tmr_gate = (
                    _velo_tmr_motion
                    /
                    (_velo_tmr_motion + _velo_tmr_tau)
                )

                # ------------------------------------------------------
                # Mid-sampling envelope.
                #
                # 0 at beginning/end; 1 around the middle.
                # Avoids disturbing very early structure formation
                # and final detail refinement.
                # ------------------------------------------------------
                _velo_tmr_phase = float(i) / max(
                    float(len(timesteps) - 1),
                    1.0,
                )

                _velo_tmr_envelope = (
                    _velo_tmr_math.sin(
                        _velo_tmr_math.pi
                        * _velo_tmr_phase
                    ) ** 2
                )

                _velo_tmr_gain = float(
                    _velo_tmr_env.get(
                        "VELO_TMR_GAIN",
                        "0.50",
                    )
                )

                _velo_tmr_clip = float(
                    _velo_tmr_env.get(
                        "VELO_TMR_CLIP_RATIO",
                        "0.01",
                    )
                )

                _velo_tmr_boost = (
                    _velo_tmr_gain
                    * _velo_tmr_gate
                    * _velo_tmr_envelope
                    * _velo_tmr_high
                )

                # ------------------------------------------------------
                # Relative global norm clip
                # ------------------------------------------------------
                _velo_tmr_base_norm = (
                    _velo_tmr_sc.norm()
                    .clamp_min(1e-6)
                )

                _velo_tmr_boost_norm = (
                    _velo_tmr_boost.norm()
                )

                _velo_tmr_max_norm = (
                    _velo_tmr_clip
                    * _velo_tmr_base_norm
                )

                if (
                    float(
                        _velo_tmr_boost_norm
                        .detach().cpu().item()
                    )
                    >
                    float(
                        _velo_tmr_max_norm
                        .detach().cpu().item()
                    )
                ):
                    _velo_tmr_boost = (
                        _velo_tmr_boost
                        * (
                            _velo_tmr_max_norm
                            / _velo_tmr_boost_norm
                            .clamp_min(1e-8)
                        )
                    )

                noise_pred = (
                    _velo_tmr_sc
                    + _velo_tmr_boost
                ).to(noise_pred.dtype)

                # Short trace for validation.
                _velo_tmr_n = int(
                    getattr(
                        self.transformer,
                        "_velo_tmr_apply_count",
                        0,
                    )
                )

                if _velo_tmr_n < 2:
                    print(
                        "[WAN_TMR] ACTIVE "
                        f"step={int(i)} "
                        f"motion={float(_velo_tmr_motion.detach().cpu()):.6f} "
                        f"gate={float(_velo_tmr_gate.detach().cpu()):.6f} "
                        f"env={_velo_tmr_envelope:.6f} "
                        f"gain={_velo_tmr_gain:.3f} "
                        f"clip={_velo_tmr_clip:.4f}"
                    )

                self.transformer._velo_tmr_apply_count = (
                    _velo_tmr_n + 1
                )

            # VELO_STR_FINAL_20260822
            #
            # Selective Temporal Restoration (STR)
            #
            # H_raw = temporal high-pass of raw SCCV
            # H_sc  = temporal high-pass after StateCons
            #
            # Only restore when StateCons reduced temporal energy:
            #
            # rho  = ||H_sc|| / ||H_raw||
            # gate = clamp(1-rho, 0, 1)
            #
            # restore = alpha * gate * envelope * (H_raw-H_sc)
            #
            if (
                velocity_do_skip
                and _velo_str_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_STR_ENABLE", "0"
                ) == "1"
            ):
                import torch.nn.functional as _velo_str_F

                _velo_str_env = __import__("os").environ
                _velo_str_math = __import__("math")

                _velo_str_raw32 = _velo_str_raw.float()
                _velo_str_sc = noise_pred.float()

                def _velo_str_highpass(x):
                    pad = _velo_str_F.pad(
                        x,
                        (0, 0, 0, 0, 1, 1),
                        mode="replicate",
                    )
                    low = _velo_str_F.avg_pool3d(
                        pad,
                        kernel_size=(3, 1, 1),
                        stride=1,
                    )
                    return x - low

                _velo_str_h_raw = _velo_str_highpass(
                    _velo_str_raw32
                )

                _velo_str_h_sc = _velo_str_highpass(
                    _velo_str_sc
                )

                # Per-sample temporal energy.
                _velo_str_dims = tuple(
                    range(1, _velo_str_h_raw.ndim)
                )

                _velo_str_eraw = (
                    _velo_str_h_raw.square()
                    .mean(dim=_velo_str_dims, keepdim=True)
                    .sqrt()
                    .clamp_min(1e-8)
                )

                _velo_str_esc = (
                    _velo_str_h_sc.square()
                    .mean(dim=_velo_str_dims, keepdim=True)
                    .sqrt()
                )

                _velo_str_rho = (
                    _velo_str_esc / _velo_str_eraw
                )

                _velo_str_gate = (
                    1.0 - _velo_str_rho
                ).clamp(0.0, 1.0)

                _velo_str_alpha = float(
                    _velo_str_env.get(
                        "VELO_STR_ALPHA",
                        "1.0",
                    )
                )

                _velo_str_clip = float(
                    _velo_str_env.get(
                        "VELO_STR_CLIP_RATIO",
                        "0.02",
                    )
                )

                # Avoid modifying the earliest/final sampling region.
                _velo_str_phase = float(i) / max(
                    float(len(timesteps) - 1),
                    1.0,
                )

                _velo_str_envelope = (
                    _velo_str_math.sin(
                        _velo_str_math.pi
                        * _velo_str_phase
                    ) ** 2
                )

                _velo_str_delta_h = (
                    _velo_str_h_raw
                    - _velo_str_h_sc
                )

                _velo_str_restore = (
                    _velo_str_alpha
                    * _velo_str_gate
                    * _velo_str_envelope
                    * _velo_str_delta_h
                )

                # Hard global relative norm clip.
                _velo_str_base_norm = (
                    _velo_str_sc.norm()
                    .clamp_min(1e-8)
                )

                _velo_str_restore_norm = (
                    _velo_str_restore.norm()
                )

                _velo_str_max_norm = (
                    _velo_str_clip
                    * _velo_str_base_norm
                )

                if (
                    _velo_str_restore_norm
                    > _velo_str_max_norm
                ):
                    _velo_str_restore = (
                        _velo_str_restore
                        * (
                            _velo_str_max_norm
                            / _velo_str_restore_norm
                            .clamp_min(1e-8)
                        )
                    )

                noise_pred = (
                    _velo_str_sc
                    + _velo_str_restore
                ).to(noise_pred.dtype)

                _velo_str_n = int(
                    getattr(
                        self.transformer,
                        "_velo_str_apply_count",
                        0,
                    )
                )

                if _velo_str_n < 2:
                    print(
                        "[WAN_STR] ACTIVE "
                        f"step={int(i)} "
                        f"rho={float(_velo_str_rho.mean().detach().cpu()):.6f} "
                        f"gate={float(_velo_str_gate.mean().detach().cpu()):.6f} "
                        f"alpha={_velo_str_alpha:.3f} "
                        f"clip={_velo_str_clip:.4f}"
                    )

                self.transformer._velo_str_apply_count = (
                    _velo_str_n + 1
                )

            # VELO_AGTMR_FINAL_20260822
            #
            # Alignment-Gated Temporal Motion Reinjection.
            #
            # Compute temporal high-pass directions:
            #   H_raw : raw SCCV
            #   H_sc  : StateCons result
            #
            # Gate by directional disagreement:
            #   g = clamp((1-cos(H_raw,H_sc))/delta, 0, 1)
            #
            if (
                velocity_do_skip
                and _velo_agtmr_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_AGTMR_ENABLE", "0"
                ) == "1"
            ):
                import torch.nn.functional as _velo_ag_F

                _velo_ag_env = __import__("os").environ
                _velo_ag_math = __import__("math")

                _velo_ag_raw = _velo_agtmr_raw.float()
                _velo_ag_sc = noise_pred.float()

                def _velo_ag_high(x):
                    pad = _velo_ag_F.pad(
                        x,
                        (0, 0, 0, 0, 1, 1),
                        mode="replicate",
                    )
                    low = _velo_ag_F.avg_pool3d(
                        pad,
                        kernel_size=(3, 1, 1),
                        stride=1,
                    )
                    return x - low

                _velo_ag_hr = _velo_ag_high(_velo_ag_raw)
                _velo_ag_hs = _velo_ag_high(_velo_ag_sc)

                dims = tuple(range(1, _velo_ag_hr.ndim))

                dot = (
                    _velo_ag_hr * _velo_ag_hs
                ).sum(dim=dims, keepdim=True)

                nr = (
                    _velo_ag_hr.square()
                    .sum(dim=dims, keepdim=True)
                    .sqrt()
                    .clamp_min(1e-8)
                )

                ns = (
                    _velo_ag_hs.square()
                    .sum(dim=dims, keepdim=True)
                    .sqrt()
                    .clamp_min(1e-8)
                )

                cos = (dot / (nr * ns)).clamp(-1.0, 1.0)

                delta = float(
                    _velo_ag_env.get(
                        "VELO_AGTMR_DELTA",
                        "0.001",
                    )
                )

                delta = max(delta, 1e-8)

                gate = (
                    (1.0 - cos) / delta
                ).clamp(0.0, 1.0)

                gain = float(
                    _velo_ag_env.get(
                        "VELO_AGTMR_GAIN",
                        "1.0",
                    )
                )

                clip_ratio = float(
                    _velo_ag_env.get(
                        "VELO_AGTMR_CLIP_RATIO",
                        "0.015",
                    )
                )

                phase = float(i) / max(
                    float(len(timesteps) - 1),
                    1.0,
                )

                envelope = (
                    _velo_ag_math.sin(
                        _velo_ag_math.pi * phase
                    ) ** 2
                )

                boost = (
                    gain
                    * gate
                    * envelope
                    * _velo_ag_hr
                )

                base_norm = (
                    _velo_ag_sc.norm()
                    .clamp_min(1e-8)
                )

                boost_norm = boost.norm()

                max_norm = (
                    clip_ratio * base_norm
                )

                if boost_norm > max_norm:
                    boost = (
                        boost
                        * (
                            max_norm
                            / boost_norm.clamp_min(1e-8)
                        )
                    )

                noise_pred = (
                    _velo_ag_sc + boost
                ).to(noise_pred.dtype)

                n = int(
                    getattr(
                        self.transformer,
                        "_velo_agtmr_count",
                        0,
                    )
                )

                if n < 3:
                    print(
                        "[WAN_AGTMR] ACTIVE "
                        f"step={int(i)} "
                        f"cos={float(cos.mean().detach().cpu()):.8f} "
                        f"gate={float(gate.mean().detach().cpu()):.6f} "
                        f"delta={delta:.6f} "
                        f"gain={gain:.3f} "
                        f"clip={clip_ratio:.4f}"
                    )

                self.transformer._velo_agtmr_count = n + 1

            # VELO_MWCR_FINAL_20260822
            #
            # Motion-Weighted Coherent Reinjection (MWCR)
            #
            # 1. Extract temporal variation from raw SCCV.
            # 2. Spatially smooth it to isolate coherent object motion
            #    rather than fine temporal texture/jitter.
            # 3. Construct a per-token motion gate.
            # 4. Reinjection is therefore concentrated on motion-rich
            #    spatial-temporal regions.
            if (
                velocity_do_skip
                and _velo_mwcr_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_MWCR_ENABLE", "0"
                ) == "1"
            ):
                import torch.nn.functional as _mw_F

                _mw_env = __import__("os").environ
                _mw_math = __import__("math")

                _mw_raw = _velo_mwcr_raw.float()
                _mw_sc = noise_pred.float()

                # --------------------------------------------------
                # Temporal high-pass:
                # [B,C,T,H,W]
                # --------------------------------------------------
                _mw_pad_t = _mw_F.pad(
                    _mw_raw,
                    (0, 0, 0, 0, 1, 1),
                    mode="replicate",
                )

                _mw_low_t = _mw_F.avg_pool3d(
                    _mw_pad_t,
                    kernel_size=(3, 1, 1),
                    stride=1,
                )

                _mw_ht = _mw_raw - _mw_low_t

                # --------------------------------------------------
                # Spatial coherence filtering.
                # Remove fine texture/jitter while preserving
                # spatially coherent temporal motion.
                # --------------------------------------------------
                _mw_k = int(
                    _mw_env.get(
                        "VELO_MWCR_SPATIAL_KERNEL",
                        "5",
                    )
                )

                if _mw_k not in (1, 3, 5, 7):
                    _mw_k = 5

                if _mw_k > 1:
                    _mw_hcoh = _mw_F.avg_pool3d(
                        _mw_ht,
                        kernel_size=(1, _mw_k, _mw_k),
                        stride=1,
                        padding=(0, _mw_k // 2, _mw_k // 2),
                    )
                else:
                    _mw_hcoh = _mw_ht

                # --------------------------------------------------
                # Per-token motion magnitude.
                #
                # Channel RMS -> [B,1,T,H,W]
                # --------------------------------------------------
                _mw_mag = (
                    _mw_hcoh.square()
                    .mean(dim=1, keepdim=True)
                    .sqrt()
                )

                # Per-sample reference motion magnitude.
                _mw_ref = (
                    _mw_mag.mean(
                        dim=(2, 3, 4),
                        keepdim=True,
                    )
                    .clamp_min(1e-8)
                )

                _mw_kappa = float(
                    _mw_env.get(
                        "VELO_MWCR_KAPPA",
                        "1.0",
                    )
                )

                # Soft token-level motion weighting:
                #
                # low-motion tokens -> ~0
                # motion-rich tokens -> ~1
                _mw_weight = (
                    _mw_mag
                    /
                    (
                        _mw_mag
                        + _mw_kappa * _mw_ref
                        + 1e-8
                    )
                ).clamp(0.0, 1.0)

                # --------------------------------------------------
                # Mid-denoising envelope.
                # Protect early semantic formation and final detail.
                # --------------------------------------------------
                _mw_phase = float(i) / max(
                    float(len(timesteps) - 1),
                    1.0,
                )

                _mw_env_t = (
                    _mw_math.sin(
                        _mw_math.pi * _mw_phase
                    ) ** 2
                )

                _mw_gain = float(
                    _mw_env.get(
                        "VELO_MWCR_GAIN",
                        "1.5",
                    )
                )

                _mw_clip = float(
                    _mw_env.get(
                        "VELO_MWCR_CLIP_RATIO",
                        "0.015",
                    )
                )

                _mw_boost = (
                    _mw_gain
                    * _mw_env_t
                    * _mw_weight
                    * _mw_hcoh
                )

                # --------------------------------------------------
                # Hard relative norm safety clip.
                # --------------------------------------------------
                _mw_base_norm = (
                    _mw_sc.norm()
                    .clamp_min(1e-8)
                )

                _mw_boost_norm = (
                    _mw_boost.norm()
                )

                _mw_max_norm = (
                    _mw_clip
                    * _mw_base_norm
                )

                if _mw_boost_norm > _mw_max_norm:
                    _mw_boost = (
                        _mw_boost
                        * (
                            _mw_max_norm
                            /
                            _mw_boost_norm.clamp_min(1e-8)
                        )
                    )

                noise_pred = (
                    _mw_sc + _mw_boost
                ).to(noise_pred.dtype)

                # --------------------------------------------------
                # Diagnostics
                # --------------------------------------------------
                _mw_n = int(
                    getattr(
                        self.transformer,
                        "_velo_mwcr_count",
                        0,
                    )
                )

                if _mw_n < 3:
                    _mw_total = (
                        _mw_ht.norm()
                        .clamp_min(1e-8)
                    )

                    _mw_coh_ratio = (
                        _mw_hcoh.norm()
                        / _mw_total
                    )

                    print(
                        "[WAN_MWCR] ACTIVE "
                        f"step={int(i)} "
                        f"k={_mw_k} "
                        f"coh={float(_mw_coh_ratio.detach().cpu()):.6f} "
                        f"weight={float(_mw_weight.mean().detach().cpu()):.6f} "
                        f"gain={_mw_gain:.3f} "
                        f"clip={_mw_clip:.4f}"
                    )

                self.transformer._velo_mwcr_count = (
                    _mw_n + 1
                )

            # VELO_AMTG_FINAL_20260822
            #
            # Anchor-Calibrated Motion-Trend Gating (AMTG)
            #
            # Real model calls provide trustworthy motion anchors.
            # At skipped steps:
            #   1) extrapolate expected normalized temporal motion
            #      from the last two real anchors;
            #   2) measure raw SCCV temporal motion;
            #   3) reinject temporal component only when the forecast
            #      exhibits a motion deficit relative to anchor trend.
            if (
                __import__("os").environ.get(
                    "VELO_AMTG_ENABLE", "0"
                ) == "1"
                and noise_pred.ndim == 5
            ):
                import torch.nn.functional as _am_F

                _am_os = __import__("os")
                _am_math = __import__("math")

                def _am_high(x):
                    pad = _am_F.pad(
                        x.float(),
                        (0, 0, 0, 0, 1, 1),
                        mode="replicate",
                    )
                    low = _am_F.avg_pool3d(
                        pad,
                        kernel_size=(3, 1, 1),
                        stride=1,
                    )
                    return x.float() - low

                def _am_motion(x):
                    h = _am_high(x)
                    h_rms = (
                        h.square()
                        .mean()
                        .sqrt()
                    )
                    x_rms = (
                        x.float()
                        .square()
                        .mean()
                        .sqrt()
                        .clamp_min(1e-8)
                    )
                    return h_rms / x_rms

                hist = getattr(
                    self.transformer,
                    "_velo_amtg_history",
                    None,
                )

                if hist is None:
                    hist = []
                    self.transformer._velo_amtg_history = hist

                # --------------------------------------------------
                # Real anchor: record motion observed from true model.
                # --------------------------------------------------
                if not velocity_do_skip:
                    m_anchor = float(
                        _am_motion(noise_pred)
                        .detach().cpu().item()
                    )

                    hist.append(
                        {
                            "step": int(i),
                            "motion": m_anchor,
                        }
                    )

                    # Only latest anchors are needed.
                    if len(hist) > 4:
                        del hist[:-4]

                # --------------------------------------------------
                # Skip: compare SCCV motion with real-anchor trend.
                # --------------------------------------------------
                elif (
                    _velo_amtg_raw is not None
                    and len(hist) >= 1
                ):
                    raw = _velo_amtg_raw.float()
                    h_raw = _am_high(raw)

                    m_pred = float(
                        _am_motion(raw)
                        .detach().cpu().item()
                    )

                    last = hist[-1]
                    m_last = float(last["motion"])

                    if len(hist) >= 2:
                        prev = hist[-2]

                        s1 = float(prev["step"])
                        s2 = float(last["step"])

                        m1 = float(prev["motion"])
                        m2 = float(last["motion"])

                        ds = max(s2 - s1, 1.0)

                        slope = (m2 - m1) / ds

                        m_ref = (
                            m2
                            + slope
                            * (float(i) - s2)
                        )
                    else:
                        m_ref = m_last

                    # Prevent unstable long-range extrapolation.
                    trend_clip = float(
                        _am_os.environ.get(
                            "VELO_AMTG_TREND_CLIP",
                            "0.20",
                        )
                    )

                    lo = m_last * (1.0 - trend_clip)
                    hi = m_last * (1.0 + trend_clip)

                    m_ref = max(lo, min(hi, m_ref))
                    m_ref = max(m_ref, 1e-8)

                    deficit = (
                        (m_ref - m_pred)
                        / m_ref
                    )

                    tau = float(
                        _am_os.environ.get(
                            "VELO_AMTG_TAU",
                            "0.0",
                        )
                    )

                    width = max(
                        float(
                            _am_os.environ.get(
                                "VELO_AMTG_WIDTH",
                                "0.02",
                            )
                        ),
                        1e-8,
                    )

                    gate = (
                        (deficit - tau)
                        / width
                    )

                    gate = max(
                        0.0,
                        min(1.0, gate),
                    )

                    gain = float(
                        _am_os.environ.get(
                            "VELO_AMTG_GAIN",
                            "1.5",
                        )
                    )

                    clip_ratio = float(
                        _am_os.environ.get(
                            "VELO_AMTG_CLIP_RATIO",
                            "0.015",
                        )
                    )

                    phase = float(i) / max(
                        float(len(timesteps) - 1),
                        1.0,
                    )

                    envelope = (
                        _am_math.sin(
                            _am_math.pi * phase
                        ) ** 2
                    )

                    boost = (
                        gain
                        * gate
                        * envelope
                        * h_raw
                    )

                    base = noise_pred.float()

                    base_norm = (
                        base.norm()
                        .clamp_min(1e-8)
                    )

                    boost_norm = boost.norm()

                    max_norm = (
                        clip_ratio
                        * base_norm
                    )

                    if boost_norm > max_norm:
                        boost = (
                            boost
                            * (
                                max_norm
                                /
                                boost_norm.clamp_min(1e-8)
                            )
                        )

                    noise_pred = (
                        base + boost
                    ).to(noise_pred.dtype)

                    n = int(
                        getattr(
                            self.transformer,
                            "_velo_amtg_apply_count",
                            0,
                        )
                    )

                    if n < 6:
                        print(
                            "[WAN_AMTG] ACTIVE "
                            f"step={int(i)} "
                            f"m_pred={m_pred:.8f} "
                            f"m_ref={m_ref:.8f} "
                            f"deficit={deficit:.6f} "
                            f"gate={gate:.6f} "
                            f"gain={gain:.3f}"
                        )

                    self.transformer._velo_amtg_apply_count = (
                        n + 1
                    )

            # VELO_TCTR_FINAL_20260822
            #
            # Trajectory-Constrained Temporal Reinjection (TCTR)
            #
            # proposal = TMR-style temporal reinjection
            #
            # Flow matching:
            #   x0(v) = x_t - sigma * v
            #
            # StateCons gives exact anchor-derived x0_target.
            #
            # Let:
            #   e = x0(StateCons) - x0_target
            #   d = -sigma * proposal
            #
            # Choose largest lambda in [0,1] satisfying:
            #
            #   ||e + lambda*d||
            #       <= (1 + budget) ||e||
            #
            # This gives an analytic per-step safe correction strength.
            #
            if (
                velocity_do_skip
                and _velo_tctr_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_TCTR_ENABLE", "0"
                ) == "1"
            ):
                import torch.nn.functional as _tc_F

                _tc_os = __import__("os")
                _tc_math = __import__("math")

                ctx = getattr(
                    self.transformer,
                    "_velo_tctr_ctx",
                    None,
                )

                if ctx is not None:
                    sigma_tc = float(ctx["sigma"])

                    target_tc = ctx["target"].to(
                        device=noise_pred.device,
                        dtype=torch.float32,
                    )

                    raw_tc = _velo_tctr_raw.float()
                    base_tc = noise_pred.float()
                    x_tc = latents.float()

                    # ----------------------------------------------
                    # Same temporal component used by successful TMR.
                    # ----------------------------------------------
                    pad_tc = _tc_F.pad(
                        raw_tc,
                        (0, 0, 0, 0, 1, 1),
                        mode="replicate",
                    )

                    low_tc = _tc_F.avg_pool3d(
                        pad_tc,
                        kernel_size=(3, 1, 1),
                        stride=1,
                    )

                    high_tc = raw_tc - low_tc

                    # Same latent-motion gate as TMR.
                    if x_tc.shape[2] > 1:
                        motion_num = (
                            (
                                x_tc[:, :, 1:]
                                - x_tc[:, :, :-1]
                            )
                            .square()
                            .mean()
                            .sqrt()
                        )
                    else:
                        motion_num = torch.zeros(
                            (),
                            device=x_tc.device,
                            dtype=x_tc.dtype,
                        )

                    motion_den = (
                        x_tc.square()
                        .mean()
                        .sqrt()
                        .clamp_min(1e-8)
                    )

                    motion_ratio = (
                        motion_num / motion_den
                    )

                    tau = float(
                        _tc_os.environ.get(
                            "VELO_TCTR_MOTION_TAU",
                            "0.02",
                        )
                    )

                    motion_gate = (
                        motion_ratio
                        / (
                            motion_ratio
                            + max(tau, 1e-8)
                        )
                    )

                    phase = float(i) / max(
                        float(len(timesteps) - 1),
                        1.0,
                    )

                    envelope = (
                        _tc_math.sin(
                            _tc_math.pi * phase
                        ) ** 2
                    )

                    gain = float(
                        _tc_os.environ.get(
                            "VELO_TCTR_GAIN",
                            "1.5",
                        )
                    )

                    proposal = (
                        gain
                        * motion_gate
                        * envelope
                        * high_tc
                    )

                    # ----------------------------------------------
                    # Same hard velocity-relative safety clip.
                    # ----------------------------------------------
                    clip_ratio = float(
                        _tc_os.environ.get(
                            "VELO_TCTR_CLIP_RATIO",
                            "0.015",
                        )
                    )

                    base_norm = (
                        base_tc.norm()
                        .clamp_min(1e-8)
                    )

                    prop_norm = proposal.norm()

                    max_prop = (
                        clip_ratio * base_norm
                    )

                    if prop_norm > max_prop:
                        proposal = (
                            proposal
                            * (
                                max_prop
                                / prop_norm.clamp_min(1e-8)
                            )
                        )

                    # ----------------------------------------------
                    # StateCons trajectory residual.
                    # ----------------------------------------------
                    x0_sc = (
                        x_tc
                        - sigma_tc * base_tc
                    )

                    e = (
                        x0_sc
                        - target_tc
                    )

                    # Effect of proposal in x0-space.
                    d = (
                        -sigma_tc * proposal
                    )

                    e_norm = (
                        e.norm()
                    )

                    d_norm = (
                        d.norm()
                    )

                    budget = float(
                        _tc_os.environ.get(
                            "VELO_TCTR_BUDGET",
                            "0.05",
                        )
                    )

                    budget = max(
                        0.0,
                        budget,
                    )

                    # ----------------------------------------------
                    # Analytic maximum lambda.
                    #
                    # Normalize inequality:
                    #
                    # 1 + 2*l*r*cos + l^2*r^2 <= q^2
                    #
                    # positive root:
                    #
                    # lmax =
                    # (-cos + sqrt(cos^2 + q^2 - 1)) / r
                    # ----------------------------------------------
                    if (
                        float(e_norm.detach().cpu()) < 1e-8
                        or
                        float(d_norm.detach().cpu()) < 1e-12
                    ):
                        lam = 0.0
                        cos_ed = 0.0
                        r = 0.0

                    else:
                        dot = (
                            (e * d).sum()
                        )

                        cos_tensor = (
                            dot
                            / (
                                e_norm
                                * d_norm
                            ).clamp_min(1e-12)
                        ).clamp(-1.0, 1.0)

                        cos_ed = float(
                            cos_tensor.detach().cpu()
                        )

                        r = float(
                            (
                                d_norm
                                / e_norm.clamp_min(1e-12)
                            )
                            .detach()
                            .cpu()
                        )

                        q = 1.0 + budget

                        disc = max(
                            0.0,
                            cos_ed * cos_ed
                            + q * q
                            - 1.0,
                        )

                        if r <= 1e-12:
                            lam_max = 1.0
                        else:
                            lam_max = (
                                -cos_ed
                                + _tc_math.sqrt(disc)
                            ) / r

                        lam = max(
                            0.0,
                            min(1.0, lam_max),
                        )

                    noise_pred = (
                        base_tc
                        + lam * proposal
                    ).to(noise_pred.dtype)

                    # ----------------------------------------------
                    # Diagnostics.
                    # ----------------------------------------------
                    after_e = (
                        x_tc
                        - sigma_tc
                        * noise_pred.float()
                        - target_tc
                    )

                    after_ratio = float(
                        (
                            after_e.norm()
                            / e_norm.clamp_min(1e-8)
                        )
                        .detach()
                        .cpu()
                    )

                    n_tc = int(
                        getattr(
                            self.transformer,
                            "_velo_tctr_print_count",
                            0,
                        )
                    )

                    if n_tc < 12:
                        print(
                            "[WAN_TCTR] ACTIVE "
                            f"step={int(i)} "
                            f"sigma={sigma_tc:.6f} "
                            f"lambda={lam:.6f} "
                            f"cos={cos_ed:.6f} "
                            f"r={r:.6f} "
                            f"after/base={after_ratio:.6f} "
                            f"budget={budget:.3f}"
                        )

                    self.transformer._velo_tctr_print_count = (
                        n_tc + 1
                    )

            # VELO_SEGTMR_FINAL_20260822
            #
            # Segment-causal version of the validated TMR1.0.
            #
            # Same TMR formula; only intervention is WHICH
            # denoising steps are allowed to receive it.
            #
            if (
                velocity_do_skip
                and _velo_segtmr_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_SEGTMR_ENABLE", "0"
                ) == "1"
            ):
                import torch.nn.functional as _sg_F

                _sg_os = __import__("os")
                _sg_math = __import__("math")

                seg_start = int(
                    _sg_os.environ.get(
                        "VELO_SEGTMR_START",
                        "6",
                    )
                )

                seg_end = int(
                    _sg_os.environ.get(
                        "VELO_SEGTMR_END",
                        "8",
                    )
                )

                mode = _sg_os.environ.get(
                    "VELO_SEGTMR_MODE",
                    "only",
                ).lower()

                inside = (
                    int(i) >= seg_start
                    and int(i) <= seg_end
                )

                if mode == "only":
                    apply_here = inside
                elif mode == "except":
                    apply_here = not inside
                else:
                    raise RuntimeError(
                        f"bad VELO_SEGTMR_MODE={mode}"
                    )

                if apply_here:
                    raw = _velo_segtmr_raw.float()
                    base = noise_pred.float()
                    xlat = latents.float()

                    # Temporal high-pass used by TMR1.0.
                    pad = _sg_F.pad(
                        raw,
                        (0, 0, 0, 0, 1, 1),
                        mode="replicate",
                    )

                    low = _sg_F.avg_pool3d(
                        pad,
                        kernel_size=(3, 1, 1),
                        stride=1,
                    )

                    high = raw - low

                    # Original TMR latent-motion gate.
                    if xlat.shape[2] > 1:
                        motion = (
                            (
                                xlat[:, :, 1:]
                                - xlat[:, :, :-1]
                            )
                            .square()
                            .mean()
                            .sqrt()
                        )
                    else:
                        motion = torch.zeros(
                            (),
                            device=xlat.device,
                            dtype=xlat.dtype,
                        )

                    latent_rms = (
                        xlat.square()
                        .mean()
                        .sqrt()
                        .clamp_min(1e-8)
                    )

                    motion_ratio = (
                        motion / latent_rms
                    )

                    tau = float(
                        _sg_os.environ.get(
                            "VELO_SEGTMR_TAU",
                            "0.02",
                        )
                    )

                    gate = (
                        motion_ratio
                        / (
                            motion_ratio
                            + max(tau, 1e-8)
                        )
                    )

                    phase = float(i) / max(
                        float(len(timesteps) - 1),
                        1.0,
                    )

                    envelope = (
                        _sg_math.sin(
                            _sg_math.pi * phase
                        ) ** 2
                    )

                    gain = float(
                        _sg_os.environ.get(
                            "VELO_SEGTMR_GAIN",
                            "1.0",
                        )
                    )

                    clip_ratio = float(
                        _sg_os.environ.get(
                            "VELO_SEGTMR_CLIP_RATIO",
                            "0.015",
                        )
                    )

                    boost = (
                        gain
                        * gate
                        * envelope
                        * high
                    )

                    base_norm = (
                        base.norm()
                        .clamp_min(1e-8)
                    )

                    boost_norm = boost.norm()

                    max_norm = (
                        clip_ratio * base_norm
                    )

                    if boost_norm > max_norm:
                        boost = (
                            boost
                            * (
                                max_norm
                                / boost_norm.clamp_min(1e-8)
                            )
                        )

                    noise_pred = (
                        base + boost
                    ).to(noise_pred.dtype)

                    print(
                        "[WAN_SEGTMR] APPLY "
                        f"step={int(i)} "
                        f"mode={mode} "
                        f"segment={seg_start}-{seg_end}"
                    )

            # VELO_PSTR_FINAL_20260822
            #
            # Phase-Selective Temporal Reinjection (PSTR)
            #
            # Validated TMR1.0 correction, but attenuate the
            # causally identified interference interval B=10..14.
            #
            if (
                velocity_do_skip
                and _velo_pstr_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_PSTR_ENABLE", "0"
                ) == "1"
            ):
                import torch.nn.functional as _ps_F

                _ps_os = __import__("os")
                _ps_math = __import__("math")

                raw = _velo_pstr_raw.float()
                base = noise_pred.float()
                xlat = latents.float()

                # Temporal high-pass: same component as TMR1.0.
                pad = _ps_F.pad(
                    raw,
                    (0, 0, 0, 0, 1, 1),
                    mode="replicate",
                )

                low = _ps_F.avg_pool3d(
                    pad,
                    kernel_size=(3, 1, 1),
                    stride=1,
                )

                high = raw - low

                # Original TMR motion gate.
                if xlat.shape[2] > 1:
                    motion = (
                        (
                            xlat[:, :, 1:]
                            - xlat[:, :, :-1]
                        )
                        .square()
                        .mean()
                        .sqrt()
                    )
                else:
                    motion = torch.zeros(
                        (),
                        device=xlat.device,
                        dtype=xlat.dtype,
                    )

                latent_rms = (
                    xlat.square()
                    .mean()
                    .sqrt()
                    .clamp_min(1e-8)
                )

                motion_ratio = motion / latent_rms

                tau = float(
                    _ps_os.environ.get(
                        "VELO_PSTR_TAU",
                        "0.02",
                    )
                )

                gate = (
                    motion_ratio
                    / (
                        motion_ratio
                        + max(tau, 1e-8)
                    )
                )

                phase = float(i) / max(
                    float(len(timesteps) - 1),
                    1.0,
                )

                envelope = (
                    _ps_math.sin(
                        _ps_math.pi * phase
                    ) ** 2
                )

                gain = float(
                    _ps_os.environ.get(
                        "VELO_PSTR_GAIN",
                        "1.0",
                    )
                )

                # Causal phase weighting.
                b_start = int(
                    _ps_os.environ.get(
                        "VELO_PSTR_B_START",
                        "10",
                    )
                )

                b_end = int(
                    _ps_os.environ.get(
                        "VELO_PSTR_B_END",
                        "14",
                    )
                )

                b_scale = float(
                    _ps_os.environ.get(
                        "VELO_PSTR_B_SCALE",
                        "0.0",
                    )
                )

                if b_start <= int(i) <= b_end:
                    phase_scale = b_scale
                else:
                    phase_scale = 1.0

                boost = (
                    gain
                    * phase_scale
                    * gate
                    * envelope
                    * high
                )

                clip_ratio = float(
                    _ps_os.environ.get(
                        "VELO_PSTR_CLIP_RATIO",
                        "0.015",
                    )
                )

                base_norm = (
                    base.norm()
                    .clamp_min(1e-8)
                )

                boost_norm = boost.norm()

                max_norm = (
                    clip_ratio * base_norm
                )

                if boost_norm > max_norm:
                    boost = (
                        boost
                        * (
                            max_norm
                            / boost_norm.clamp_min(1e-8)
                        )
                    )

                noise_pred = (
                    base + boost
                ).to(noise_pred.dtype)

                n = int(
                    getattr(
                        self.transformer,
                        "_velo_pstr_print_count",
                        0,
                    )
                )

                if n < 12:
                    print(
                        "[WAN_PSTR] ACTIVE "
                        f"step={int(i)} "
                        f"phase_scale={phase_scale:.3f} "
                        f"gain={gain:.3f}"
                    )

                self.transformer._velo_pstr_print_count = n + 1

            # VELO_SIAC_FINAL_20260822
            #
            # Sampler-Impact Adaptive Consistency (SIAC)
            #
            # Compare two counterfactual NEXT sampler states:
            #   raw SCCV
            #   StateCons-corrected velocity
            #
            # If StateCons would suppress temporal state evolution,
            # automatically shrink the StateCons correction.
            #
            if (
                velocity_do_skip
                and _velo_siac_raw is not None
                and noise_pred.ndim == 5
                and __import__("os").environ.get(
                    "VELO_SIAC_ENABLE", "0"
                ) == "1"
            ):
                _si_os = __import__("os")

                raw = _velo_siac_raw.float()
                sc = noise_pred.float()
                x = latents.float()

                # FlowMatch Euler:
                # x_next = x + (sigma_next - sigma) * v
                sigmas = self.scheduler.sigmas

                sigma = sigmas[i]
                sigma_next = sigmas[i + 1]

                if hasattr(sigma, "to"):
                    sigma = sigma.to(
                        device=x.device,
                        dtype=x.dtype,
                    )
                if hasattr(sigma_next, "to"):
                    sigma_next = sigma_next.to(
                        device=x.device,
                        dtype=x.dtype,
                    )

                ds = (sigma_next - sigma).float()

                x_raw = x + ds * raw
                x_sc = x + ds * sc

                eps = 1e-8

                def _temporal_ratio(z):
                    zrms = (
                        z.square()
                        .mean()
                        .sqrt()
                        .clamp_min(eps)
                    )

                    if z.shape[2] <= 1:
                        return z.new_zeros(())

                    drms = (
                        (
                            z[:, :, 1:]
                            - z[:, :, :-1]
                        )
                        .square()
                        .mean()
                        .sqrt()
                    )

                    return drms / zrms

                m_raw = _temporal_ratio(x_raw)
                m_sc = _temporal_ratio(x_sc)

                collapse = (
                    (m_raw - m_sc)
                    / m_raw.clamp_min(eps)
                ).clamp(0.0, 1.0)

                # Also require that StateCons has a non-trivial
                # effect on the actual next sampler state.
                state_impact = (
                    (x_sc - x_raw)
                    .square()
                    .mean()
                    .sqrt()
                    / x_raw.square()
                    .mean()
                    .sqrt()
                    .clamp_min(eps)
                )

                # Parameter-light bounded significance.
                significance = (
                    state_impact
                    / (
                        state_impact
                        + 0.01
                    )
                ).clamp(0.0, 1.0)

                risk = (
                    collapse * significance
                ).clamp(0.0, 1.0)

                min_trust = float(
                    _si_os.environ.get(
                        "VELO_SIAC_MIN_TRUST",
                        "0.25",
                    )
                )

                trust = (
                    1.0 - risk
                ).clamp(
                    min=min_trust,
                    max=1.0,
                )

                # Shrink ONLY the StateCons intervention.
                # Do not inject a hand-designed motion component.
                noise_pred = (
                    raw
                    + trust * (sc - raw)
                ).to(noise_pred.dtype)

                n = int(
                    getattr(
                        self.transformer,
                        "_velo_siac_print_count",
                        0,
                    )
                )

                if n < 16:
                    print(
                        "[WAN_SIAC] "
                        f"step={int(i)} "
                        f"mraw={float(m_raw):.6f} "
                        f"msc={float(m_sc):.6f} "
                        f"collapse={float(collapse):.6f} "
                        f"impact={float(state_impact):.6f} "
                        f"risk={float(risk):.6f} "
                        f"trust={float(trust):.6f}"
                    )

                self.transformer._velo_siac_print_count = n + 1

            # VELO_ATJP_V2_FINAL_HOOK
            if (
                velocity_do_skip
                and _velo_atjp_on()
            ):
                _atjp_coord = (
                    float(i)
                    if str(
                        getattr(
                            self.transformer,
                            "velocity_skip_time_parameterization",
                            "scheduler",
                        )
                    ).lower() == "step"
                    else float(scheduler_coord)
                )

                noise_pred = _velo_atjp_apply(
                    self.transformer,
                    int(i),
                    _atjp_coord,
                    noise_pred,
                )

                        # VELO_SEMEM_POST_TMR
            if (
                velocity_do_skip
                and _velo_semem_on()
                and _velo_semem_pre is not None
            ):
                noise_pred=_velo_semem_apply(
                    self.transformer,
                    _velo_semem_pre,
                    noise_pred,
                )

            # VELO_TMR_TRACE_FINAL_20260822
            #
            # READ ONLY. No assignment to noise_pred.
            # With every other experimental branch disabled:
            #   corr = actual TMR correction.
            if (
                velocity_do_skip
                and _velo_tmr_trace_pre is not None
                and __import__("os").environ.get(
                    "VELO_TMR_TRACE_ENABLE", "0"
                ) == "1"
                and noise_pred.ndim == 5
            ):
                _tt_os = __import__("os")
                _tt_math = __import__("math")

                pre = _velo_tmr_trace_pre
                after = noise_pred.float()
                corr = after - pre

                eps = 1e-8

                def _rms(x):
                    return (
                        x.square()
                        .mean()
                        .sqrt()
                    )

                pre_rms = _rms(pre).clamp_min(eps)
                corr_rms = _rms(corr)

                corr_rel = corr_rms / pre_rms

                # Temporal derivative fields.
                dt_pre = (
                    pre[:, :, 1:]
                    - pre[:, :, :-1]
                )
                dt_corr = (
                    corr[:, :, 1:]
                    - corr[:, :, :-1]
                )
                dt_after = (
                    after[:, :, 1:]
                    - after[:, :, :-1]
                )

                dt_pre_rms = (
                    _rms(dt_pre)
                    .clamp_min(eps)
                )
                dt_corr_rms = _rms(dt_corr)
                dt_after_rms = _rms(dt_after)

                dt_rel = (
                    dt_corr_rms
                    / dt_pre_rms
                )

                a = dt_pre.flatten()
                b = dt_corr.flatten()

                dt_cos = (
                    (a * b).sum()
                    / (
                        a.norm().clamp_min(eps)
                        * b.norm().clamp_min(eps)
                    )
                )

                dt_gain = (
                    dt_after_rms
                    / dt_pre_rms
                )

                # How localized is the temporal correction spatially?
                # top10_share high => correction concentrated in a
                # relatively small spatial region.
                emap = (
                    dt_corr.square()
                    .mean(dim=(1, 2))
                    .flatten(1)
                )

                k = max(
                    1,
                    int(
                        round(
                            0.10
                            * emap.shape[1]
                        )
                    ),
                )

                top = torch.topk(
                    emap,
                    k=k,
                    dim=1,
                ).values.sum(dim=1)

                total = (
                    emap.sum(dim=1)
                    .clamp_min(eps)
                )

                top10_share = (
                    top / total
                ).mean()

                # Temporal-mean component should tell us whether
                # TMR is altering frame-common appearance/structure.
                mean_pre = pre.mean(
                    dim=2
                )

                mean_corr = corr.mean(
                    dim=2
                )

                mean_corr_rel = (
                    mean_corr.flatten(1)
                    .norm(dim=1)
                    /
                    mean_pre.flatten(1)
                    .norm(dim=1)
                    .clamp_min(eps)
                ).mean()

                # Reconstruct the gate input used by TMR.
                xlat = latents.float()

                if xlat.shape[2] > 1:
                    latent_motion = (
                        (
                            xlat[:, :, 1:]
                            - xlat[:, :, :-1]
                        )
                        .square()
                        .mean()
                        .sqrt()
                    )
                else:
                    latent_motion = torch.zeros(
                        (),
                        device=xlat.device,
                    )

                latent_rms = (
                    xlat.square()
                    .mean()
                    .sqrt()
                    .clamp_min(eps)
                )

                motion_ratio = (
                    latent_motion
                    / latent_rms
                )

                tau = float(
                    _tt_os.environ.get(
                        "VELO_TMR_TAU",
                        "0.02",
                    )
                )

                gate = (
                    motion_ratio
                    / (
                        motion_ratio
                        + max(tau, eps)
                    )
                )

                phase = (
                    float(i)
                    / max(
                        float(
                            len(timesteps) - 1
                        ),
                        1.0,
                    )
                )

                envelope = (
                    _tt_math.sin(
                        _tt_math.pi * phase
                    ) ** 2
                )

                print(
                    "[WAN_TMR_TRACE] "
                    f"step={int(i)} "
                    f"corr_rel={float(corr_rel):.8f} "
                    f"dt_rel={float(dt_rel):.8f} "
                    f"dt_cos={float(dt_cos):.8f} "
                    f"dt_gain={float(dt_gain):.8f} "
                    f"top10={float(top10_share):.8f} "
                    f"mean_corr={float(mean_corr_rel):.8f} "
                    f"motion={float(motion_ratio):.8f} "
                    f"gate={float(gate):.8f} "
                    f"env={float(envelope):.8f}"
                )

            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            if callback_on_step_end is not None:
                callback_kwargs = {}
                for k in callback_on_step_end_tensor_inputs:
                    callback_kwargs[k] = locals()[k]
                callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                latents = callback_outputs.pop("latents", latents)
                prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

            # call the callback, if provided
            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                progress_bar.update()

            if XLA_AVAILABLE:
                xm.mark_step()

    if velocity_skip_enabled:
        state = getattr(self.transformer, "velocity_skip_state", None) or {}
        taken = [int(x) for x in state.get("actual_steps", [])]
        self.transformer.velocity_skip_actual_steps_taken = list(taken)
        strict_nfe = bool(
            getattr(self.transformer, "velocity_skip_strict_nfe", True)
        )
        dynamic_steps = getattr(
            self.transformer, "velocity_skip_dynamic_anchor_steps", None
        ) or set()
        if strict_nfe and not dynamic_steps and taken != resolved_velocity_steps:
            raise RuntimeError(
                "Exact-NFE validation failed: "
                f"expected anchors {resolved_velocity_steps}, got {taken}."
            )

    if _velo_sc_on():
        print(
            "[WAN_STATECONS] SUMMARY "
            f"anchors={getattr(self.transformer, '_velo_statecons_anchor_count', 0)} "
            f"corrections={getattr(self.transformer, '_velo_statecons_apply_count', 0)}"
        )

    self._current_timestep = None

    if not output_type == "latent":
        latents = latents.to(self.vae.dtype)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents = latents / latents_std + latents_mean
        video = self.vae.decode(latents, return_dict=False)[0]
        video = self.video_processor.postprocess_video(video, output_type=output_type)
    else:
        video = latents

    # Offload all models
    self.maybe_free_model_hooks()

    if not return_dict:
        return (video,)

    return WanPipelineOutput(frames=video)
