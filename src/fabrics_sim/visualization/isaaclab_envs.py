"""Small Isaac Lab env/cloner helpers used by examples."""

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from pxr import Usd


def _to_float_tuple(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    return tuple(float(v) for v in value)


def articulation_root_paths(
    stage: "Usd.Stage", root_path: str, *, preferred_leaf_name: str | None = None
) -> list[str]:
    """Return active ArticulationRootAPI prim paths under a robot prim."""
    from pxr import Usd, UsdPhysics

    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim:
        raise ValueError(f"Invalid robot prim: {root_path}")
    roots = [
        str(prim.GetPath())
        for prim in Usd.PrimRange(root_prim)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if preferred_leaf_name is not None:
        preferred = [path for path in roots if path.rsplit("/", 1)[-1] == preferred_leaf_name]
        if preferred:
            return preferred
    return roots


def articulation_root_suffix(stage, source_robot_path, *, preferred_leaf_name=None):
    """Return the Isaac Lab articulation-root suffix relative to a robot prim."""
    roots = articulation_root_paths(
        stage, source_robot_path, preferred_leaf_name=preferred_leaf_name
    )
    if len(roots) != 1:
        raise RuntimeError(
            f"expected one articulation root under {source_robot_path}, found {roots}"
        )
    root = roots[0]
    if not root.startswith(source_robot_path):
        raise RuntimeError(f"articulation root {root} is not under {source_robot_path}")
    return root[len(source_robot_path) :], root


def spawn_cloned_robot_envs(
    sim,
    *,
    usd_path,
    batch_size,
    device,
    local_position,
    spacing=3.0,
    variants=None,
    activate_contact_sensors=False,
):
    """Spawn one source robot under /World/envs/env_0 and clone envs.

    This mirrors the Isaac Lab tutorial/RL scene topology:

        /World/envs/env_0/Robot
        /World/envs/env_1/Robot
        ...

    Robot sim-readiness belongs in the referenced USD. The runtime path only
    selects variants and clones envs through Isaac Lab.
    """
    import isaaclab.sim as sim_utils
    from isaaclab import cloner
    from isaaclab.assets import ArticulationCfg

    stage = sim.stage
    stage.DefinePrim("/World/envs", "Xform")
    stage.DefinePrim("/World/envs/env_0", "Xform")

    positions, _ = cloner.grid_transforms(batch_size, spacing)
    env_origins = torch.as_tensor(positions, device=device, dtype=torch.float32)
    local_position = torch.as_tensor(local_position, device=device, dtype=torch.float32)

    source_env_path = "/World/envs/env_0"
    source_robot_path = f"{source_env_path}/Robot"
    spawn_cfg = sim_utils.UsdFileCfg(
        usd_path=str(usd_path),
        activate_contact_sensors=activate_contact_sensors,
        variants=dict(variants or {}),
    )
    spawn_cfg.func(
        source_robot_path,
        spawn_cfg,
        translation=_to_float_tuple(local_position),
    )

    env_ids = np.arange(batch_size, dtype=np.int64)
    with cloner.disabled_fabric_change_notifies(stage, restore=False):
        cloner.usd_replicate(
            stage,
            [source_env_path],
            ["/World/envs/env_{}"],
            env_ids,
            positions=positions,
        )

    from fabrics_sim.visualization.usd_world_anchors import place_world_anchors

    for env_id in range(batch_size):
        place_world_anchors(stage, f"/World/envs/env_{env_id}/Robot")

    # USD is already authored above; this manifest routes the homogeneous
    # environment row to the active physics backend without spawning it again.
    robot_cfg = ArticulationCfg(prim_path="/World/envs/env_.*/Robot", spawn=None)
    clone_plan = cloner.clone_plan_from_env_0(
        cloner.CloneCfg(),
        [robot_cfg],
        batch_size,
        spacing,
        positions=positions,
    )

    return SimpleNamespace(
        clone_plan=clone_plan,
        env_origins=env_origins,
        local_position=local_position,
        robot_base_positions=env_origins + local_position,
        source_env_path=source_env_path,
        source_robot_path=source_robot_path,
        num_envs=batch_size,
        device=device,
        articulation_prim_path="/World/envs/env_.*/Robot",
    )


def replicate_cloned_env_physics(sim, env_info):
    """Dispatch the original clone plan after asset construction, before reset."""
    from isaaclab import cloner

    plan = env_info.clone_plan
    if sim.get_clone_plan() is not plan:
        raise RuntimeError("Robot environments no longer own the active clone plan")
    cloner.replicate(plan)
    return plan
