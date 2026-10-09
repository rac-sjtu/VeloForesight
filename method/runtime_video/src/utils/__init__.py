"""Method-only interface for the recovered video forward adapters.

The archived adapters also contain dormant feature-cache baseline branches.
Those branches are unavailable from this release entry; direct-velocity
sampling never calls either feature extrapolation helper.
"""


def set_method(method):
    if method != "velocity_skip":
        raise RuntimeError("The method entry supports velocity_skip only")


def set_w(value):
    pass


def set_lam(value):
    pass


def set_m(value):
    pass


def step_derivative_approximation(*args, **kwargs):
    raise RuntimeError("Feature-cache baselines are outside the method runtime")


def step_taylor_formula(*args, **kwargs):
    raise RuntimeError("Feature-cache baselines are outside the method runtime")
