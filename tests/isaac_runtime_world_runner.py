#!/usr/bin/env python3
# ruff: noqa: E402
"""Check per-environment world poses, moving colliders, and the exit callback in Kit."""

import argparse
import os
import traceback
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from fabrics_sim.utils.isaaclab_launcher import (
    add_fabrics_isaaclab_args,
    launch_isaaclab_app,
    physics_cfg_from_args,
    uses_kit_visualizer,
)

parser = argparse.ArgumentParser(description=__doc__)
add_fabrics_isaaclab_args(parser)
args = parser.parse_args()
app = launch_isaaclab_app(args)

import carb.input
import isaaclab.sim as sim_utils
import omni.physx

from fabrics_sim.utils.path_utils import get_robot_config_path
from fabrics_sim.visualization.isaaclab_robot_runtime import IsaacLabRobotRuntime
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel


class RuntimeWithContactProbes(IsaacLabRobotRuntime):
    def _add_world_objects(self, world_model: WorldMeshesModel) -> list[torch.Tensor]:
        from isaaclab.assets import RigidObject, RigidObjectCfg

        poses = super()._add_world_objects(world_model)
        self.probes = []
        for probe_index in range(2):
            cfg = sim_utils.SphereCfg(
                radius=0.04,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            )
            for env_id in range(2):
                cfg.func(
                    f"/World/envs/env_{env_id}/Probe_{probe_index}",
                    cfg,
                    translation=(0.0, 0.0, 3.0),
                )
            self.probes.append(
                RigidObject(
                    RigidObjectCfg(
                        prim_path=f"/World/envs/env_.*/Probe_{probe_index}",
                        spawn=None,
                    )
                )
            )
        return poses


def main() -> None:
    with open(get_robot_config_path("franka.yaml"), encoding="utf-8") as stream:
        config = yaml.safe_load(stream)["robot"]
    names = [joint for part in config["body_parts"] for joint in part["joint_names"]]
    world = WorldMeshesModel(2, 3, args.device, world_filename="franka_boxes")
    world.set_transform("table", 0, (2.0, 1.0, 1.0), (0.0, 0.0, 0.0, 1.0))
    world.set_transform("table", 1, (-2.0, -1.0, 1.5), (0.0, 0.0, 0.0, 1.0))
    # Headless PhysX normally disables scene queries; enable them for the raycast checks.
    with patch.object(
        sim_utils,
        "SimulationCfg",
        partial(sim_utils.SimulationCfg, enable_scene_query_support=True),
    ):
        runtime = RuntimeWithContactProbes(
            config["viz_robot_dir_name"],
            config["viz_robot_name"],
            2,
            args.device,
            world,
            0.1,
            names,
            asset_tree=config["asset_tree"],
            root_mode="fixed",
            simulation_app=app,
            physics_cfg=physics_cfg_from_args(args),
            viewer_enabled=uses_kit_visualizer(args),
        )
    try:
        body = runtime.world_objects[0]
        initial = torch.stack([world.get_object_transform("table", i) for i in range(2)]).clone()
        initial[:, :3] += runtime.robot_base_positions
        torch.testing.assert_close(body.data.root_link_pose_w.torch, initial, atol=1e-5, rtol=0)
        assert not runtime.world.stage.GetPrimAtPath("/World/DynamicObjectMarkers")

        goal = initial.clone()
        goal[:, 0] += 1.0
        goal[1, 3:7] = torch.tensor([0.0, 0.0, 0.70710678, 0.70710678], device=args.device)
        for i in range(2):
            runtime.object_handles[i][0].set_world_pose(goal[i, :3], goal[i, 3:7])
        for probe, poses in zip(runtime.probes, (goal, initial), strict=True):
            probe_poses = poses.clone()
            probe_poses[:, 2] += 0.5
            probe_poses[:, 3:6] = 0.0
            probe_poses[:, 6] = 1.0
            probe.write_root_pose_to_sim_index(root_pose=probe_poses)
        q, _ = runtime.get_joint_state()
        for _ in range(90):
            runtime.step(q, torch.zeros_like(q), render=False)
        body.update(1.5)
        torch.testing.assert_close(body.data.root_link_pose_w.torch, goal, atol=1e-5, rtol=0)
        for probe in runtime.probes:
            probe.update(1.5)
        new_z = runtime.probes[0].data.root_link_pose_w.torch[:, 2]
        old_z = runtime.probes[1].data.root_link_pose_w.torch[:, 2]
        torch.testing.assert_close(new_z, goal[:, 2] + 0.015 + 0.04, atol=0.01, rtol=0)
        assert torch.all(old_z < 0.1), old_z
        query = omni.physx.get_physx_scene_query_interface()
        # GPU pose writes leave the CPU scene-query cache stale in Isaac 6.1.
        # Contacts above check the actual solver on both devices; raycasts additionally run on CPU.
        for i in range(2) if args.device == "cpu" else ():
            origin = goal[i, :3].cpu().tolist()
            origin[1] += 0.15  # avoid the contact probe
            origin[2] += 1.0
            hit = query.raycast_closest(tuple(origin), (0.0, 0.0, -1.0), 3.0)
            assert hit["hit"] and hit["rigidBody"] == f"/World/envs/env_{i}/Object_1", hit
            old_origin = initial[i, :3].cpu().tolist()
            old_origin[1] += 0.15
            old_origin[2] += 1.0
            old_hit = query.raycast_closest(tuple(old_origin), (0.0, 0.0, -1.0), 3.0)
            assert not old_hit["hit"] or old_hit["rigidBody"] != hit["rigidBody"], old_hit
        assert not runtime.should_exit()
        runtime._on_keyboard_event(
            SimpleNamespace(
                type=carb.input.KeyboardEventType.KEY_PRESS, input=carb.input.KeyboardInput.ESCAPE
            )
        )
        assert runtime.should_exit()
        print(
            "[runtime-world] PASS: distinct poses, contact at moved collider only, no duplicate markers, ESC exit",
            flush=True,
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        # Kit's fast shutdown can replace the process exit status.
        os._exit(1)
    app.close()
