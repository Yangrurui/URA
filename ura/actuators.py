"""Vectorized PartyMimic actuator controls for fixed motor parameters."""

import inspect
import os
from copy import copy


def vector_control(sim):
    """Build motor tables after applying wear or sampling new nominal gains.

    The stock setup validates control order, delays, symmetry and gain layouts.
    Run it on a copy so compiled post-step functions never replace the caller's
    sensors or termination rules. Use eager Torch to retain FP32 rounding.
    """
    if os.getenv("URA_VECTOR_CONTROL", "1") == "0" or not hasattr(sim, "_init_fast_actor"):
        return None, None
    probe = copy(sim)
    probe._fast_act = probe._fast_ctrl_c = None
    probe._init_fast_actor()
    if probe._fast_act is None:
        return None, None
    return inspect.unwrap(probe._fast_ctrl_c), probe._fast_act
