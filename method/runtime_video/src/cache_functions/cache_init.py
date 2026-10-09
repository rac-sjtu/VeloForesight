"""Initialize per-sample forward counters for direct-velocity sampling.

The released method never uses the archived feature forecaster. The keys
below preserve its adapter interface while avoiding that baseline dependency.
"""


def cache_init(transformer):
    cache = {-1: {}, "hidden": {}, "firstblock_hidden": {}}
    cache_index = {-1: {}, "layer_index": {}}
    # The recovered adapter defaults to Taylor bookkeeping when mode is
    # unset. Direct-velocity sampling bypasses the Taylor predictor, but its
    # forward adapter still initializes this per-sample dictionary.
    mode = getattr(transformer, "mode", None) or "Taylor"
    if mode not in ("Taylor", "original"):
        raise RuntimeError(f"Unsupported feature-cache mode in method runtime: {mode}")
    cache_dic = {
        "cache_counter": 0,
        "taylor_cache": mode == "Taylor",
        "Delta-DiT": False,
        "cache_type": "random",
        "cache_index": cache_index,
        "cache": cache,
        "fresh_ratio_schedule": "ToCa",
        "fresh_ratio": 0.0,
        "fresh_threshold": 2 if mode == "Taylor" else 1,
        "force_fresh": "global",
        "soft_fresh_weight": 0.0,
        "max_order": (getattr(transformer, "order", None) or 1) if mode == "Taylor" else 0,
        "first_enhance": 3,
    }
    if mode == "Taylor":
        cache_dic["firstblock_max_order"] = 1
    current = {
        "block_activated_steps": [0],
        "activated_steps": [0],
        "step": 0,
        "num_steps": transformer.num_steps,
    }
    return cache_dic, current
