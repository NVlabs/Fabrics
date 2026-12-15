"""Resolve articulation initial positions before Isaac Lab creates tensor views."""

import math
import re
from collections.abc import Mapping


def initial_joint_positions_from_stage(
    stage, robot_prim_path: str, overrides: Mapping[str, float] | None = None
) -> dict[str, float]:
    """Read joint positions in radians/meters from USD and optional explicit targets.

    Unauthored positions use zero projected into the authored limits. This
    matters for joints whose legal range excludes zero: Isaac Lab validates the
    initial pose before the runtime can access its tensor views.
    """
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(robot_prim_path)
    if not root:
        raise ValueError(f"Invalid robot prim: {robot_prim_path}")
    result = {}
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            axis, scale = "angular", math.pi / 180.0
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            axis, scale = "linear", 1.0
        else:
            continue
        enabled = prim.GetAttribute("physics:jointEnabled")
        if enabled and enabled.Get() is False:
            continue
        name = prim.GetName()
        value = 0.0
        for attr_name in (f"state:{axis}:physics:position", f"drive:{axis}:physics:targetPosition"):
            attr = prim.GetAttribute(attr_name)
            if attr and attr.HasAuthoredValueOpinion():
                value = float(attr.Get()) * scale
                break
        if overrides is not None and name in overrides:
            value = float(overrides[name])
        lower = float(prim.GetAttribute("physics:lowerLimit").Get()) * scale
        upper = float(prim.GetAttribute("physics:upperLimit").Get()) * scale
        if lower > upper:
            raise ValueError(f"Invalid USD joint limits for {name}: {lower} > {upper}")
        if not math.isfinite(value):
            raise ValueError(f"Non-finite initial joint position for {name}: {value}")
        result[f"^{re.escape(name)}$"] = min(max(value, lower), upper)
    return result
