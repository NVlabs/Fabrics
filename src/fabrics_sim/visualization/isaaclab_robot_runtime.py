"""Small Isaac Lab robot runtime.

This follows the Isaac Lab tutorial structure instead of maintaining a custom
stage layout:

1. create a SimulationContext,
2. spawn one source asset at ``/World/envs/env_0/Robot``,
3. clone ``/World/envs/env_0`` to ``/World/envs/env_*``,
4. control one batched ``Articulation`` view.
"""

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch

from fabrics_sim.utils.usd_variants import merge_usd_variants, validate_usd_variant

if TYPE_CHECKING:
    import carb.input
    from isaaclab.assets import RigidObject

    from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel


def _to_float_tuple(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    return tuple(float(v) for v in value)


def _to_numpy(value, dtype=np.float32):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _marker_indices_from_distances(distances, color_bins, engage_depth):
    # Bins 0..(color_bins-2) ramp over (0, engage_depth]; the final bin fires
    # ONLY on negative distance so max color means actual penetration.
    if isinstance(distances, torch.Tensor):
        dists = distances.detach().reshape(-1)
        t = 1.0 - torch.clamp(dists / float(engage_depth), 0.0, 1.0)
        indices = torch.round(t * (color_bins - 2)).to(torch.int32)
        indices[dists < 0.0] = color_bins - 1
        return indices.cpu().numpy()
    dists = np.asarray(distances, dtype=np.float32).reshape(-1)
    t = 1.0 - np.clip(dists / float(engage_depth), 0.0, 1.0)
    indices = np.rint(t * (color_bins - 2)).astype(np.int32)
    indices[dists < 0.0] = color_bins - 1
    return indices


def _normalize_root_mode(root_mode):
    if root_mode == "fixed_world":
        return "fixed"
    if root_mode not in ("fixed", "floating"):
        raise ValueError(f"root_mode must be 'fixed' or 'floating', got {root_mode!r}")
    return root_mode


def runtime_variant_selections(
    usd_path: str, root_mode: str, usd_variants: dict[str, str] | None = None
) -> dict[str, str]:
    """Validate explicit choices and add defaults supported by the selected profile."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise ValueError(f"Could not open robot USD: {usd_path}")
    root = stage.GetDefaultPrim()
    selections = merge_usd_variants(usd_variants)
    required = {"baseFixture": _normalize_root_mode(root_mode), "Physics": "physx"}
    for name, selection in required.items():
        if name in selections and selections[name] != selection:
            raise ValueError(
                f"USD variant {name}={selections[name]!r} conflicts with runtime {selection!r}"
            )
        selections[name] = selection
    if root and root.GetVariantSets().HasVariantSet("collisionSpheres"):
        selections.setdefault("collisionSpheres", "hidden")
    for name, selection in selections.items():
        validate_usd_variant(root, name, selection)
    return selections


def articulation_joint_indices(
    fabric_names: list[str], articulation_names: list[str], base_names: list[str]
) -> list[int]:
    """Require matching active joints, allowing explicitly modeled virtual base DOFs."""
    modeled_base = set(base_names) & set(articulation_names)
    if modeled_base and modeled_base != set(base_names):
        raise ValueError("Mobile base joints must all be modeled or all be virtual")
    missing = set(fabric_names) - set(articulation_names) - set(base_names)
    extra = set(articulation_names) - set(fabric_names)
    if missing or extra:
        raise ValueError(
            "Controller and articulation joints differ; select matching USD variants. "
            f"Missing in articulation: {sorted(missing)}; extra: {sorted(extra)}"
        )
    return [fabric_names.index(name) for name in articulation_names]


class _RigidObjectPoseHandle:
    """Route a visualizer pose update to the same body used by physics."""

    def __init__(self, body: "RigidObject", env_index: int) -> None:
        self._body = body
        self._env_ids = torch.tensor([env_index], device=body.device, dtype=torch.long)
        self._pose = torch.zeros(1, 7, device=body.device)
        self._pose[:, 6] = 1.0

    def set_world_pose(
        self, position: torch.Tensor, orientation: torch.Tensor | None = None
    ) -> None:
        self._pose[0, :3] = torch.as_tensor(position, device=self._pose.device)
        if orientation is not None:
            self._pose[0, 3:] = torch.as_tensor(orientation, device=self._pose.device)
        self._body.write_root_pose_to_sim_index(root_pose=self._pose, env_ids=self._env_ids)


class IsaacLabRobotRuntime:
    """Minimal batched Isaac Lab robot runtime for fabric examples."""

    def __init__(
        self,
        robot_dir_name,
        robot_name,
        batch_size,
        device,
        world_model,
        vertical_offset,
        fabric_joint_names,
        base_joint_names=None,
        base_pd_kv_lin=100.0,
        base_pd_kv_ang=5.0,
        spacing=3.0,
        physics_dt=1.0 / 120.0,
        rendering_dt=1.0 / 60.0,
        root_mode="floating",
        robot_usd_path=None,
        usd_variants=None,
        simulation_app=None,
        physics_cfg=None,
        viewer_enabled=True,
        mode="physics",
        sphere_radii=None,
        base_force_limit=None,
        base_force_at_contacts=False,
        wheel_contact_drop=0.032,
        filter_inter_robot_collisions=False,
        wheel_friction=None,
        wheel_shape_name="wheel_sphere",
        *,
        asset_tree: str,
    ):
        """Batched Isaac Lab runtime.

        :param asset_tree: explicitly bound robot tree used unless robot_usd_path is supplied.
        :param simulation_app: app returned by ``launch_isaaclab_app``; its resolved
            config supplies the physics, device and viewer choices. If omitted,
            this runtime launches and owns the app.

        The mobile-base options below default to the behaviour this runtime had
        before they existed, so every other robot and example is unchanged:

        :param base_force_limit: cap on the horizontal chassis wrench (N), or
            None for unbounded. A scalar applies to every environment; a
            per-environment tensor lets the bound follow each robot's own
            overturning threshold (see :meth:`set_base_force_limit`). The wheel
            spheres are fixed colliders, so propulsion never passes through
            friction and the velocity loop can otherwise push arbitrarily hard;
            a real omni base is bounded by traction, and a force applied a
            CoM-height below the mass it pushes overturns the robot before it
            accelerates it.
        :param base_force_at_contacts: apply the chassis wrench at the wheel
            contact plane (world x/y of the root, root z minus
            ``wheel_contact_drop``) instead of the chassis body centre. Powered
            wheels transmit traction where they touch the ground; the same net
            force applied a chassis height above adds a pitching moment the real
            machine never experiences.
        :param wheel_contact_drop: distance from the root origin down to the
            contact plane (m). E.g. wheel spheres at local z +0.044 with
            radius 0.076 touch 0.032 m below the chassis origin.
        :param wheel_friction: when set, author one physics material with this
            static and dynamic friction (combine mode ``min``) and bind it to
            every collider whose prim name contains ``wheel_shape_name`` before
            the first reset, so the wheel contacts use it regardless of the
            ground material. The composed physics USDs author no physics
            material, so the wheels otherwise ride the scene default.
        :param filter_inter_robot_collisions: give every environment its own
            PhysX collision group so robots pass through each other while still
            colliding with the ground plane. Base targets are drawn across the
            omni joints' +-10 m range, so without this a neighbour can drive
            into a robot and knock it over.
        """
        from fabrics_sim.utils.path_utils import get_robot_usd_path

        self.device = device
        self.batch_size = int(batch_size)
        self.fabric_joint_names = list(fabric_joint_names)
        self.base_joint_names = list(base_joint_names or [])
        self.base_pd_kv_lin = float(base_pd_kv_lin)
        self.base_pd_kv_ang = float(base_pd_kv_ang)
        self.base_force_at_contacts = bool(base_force_at_contacts)
        self._wheel_contact_drop = float(wheel_contact_drop)
        self._base_force_limit = None
        self.set_base_force_limit(base_force_limit)
        self._filter_inter_robot_collisions = bool(filter_inter_robot_collisions)
        self._wheel_friction = None if wheel_friction is None else float(wheel_friction)
        self._wheel_shape_name = str(wheel_shape_name)
        self.wheel_collider_count = 0
        self.root_mode = _normalize_root_mode(root_mode)
        usd_path = (
            str(robot_usd_path)
            if robot_usd_path is not None
            else get_robot_usd_path(asset_tree, robot_dir_name, robot_name)
        )
        variants = runtime_variant_selections(usd_path, self.root_mode, usd_variants)
        if mode not in ("kinematics", "physics"):
            raise ValueError(f"Unsupported runtime mode: {mode!r}")
        self.mode = mode
        self.viewer_enabled = bool(viewer_enabled)
        self._physics_dt = float(physics_dt)
        self._substeps_per_control = max(1, int(round(float(rendering_dt) / float(physics_dt))))
        self._exit_requested = False
        self._keyboard_subscription = None
        self._sphere_view = None
        self._frame_markers = None
        self._num_spheres = len(sphere_radii) if sphere_radii else 0
        self.num_spheres = self._num_spheres

        if self.base_joint_names and len(self.base_joint_names) != 3:
            raise ValueError("base_joint_names must contain exactly 3 names")
        self.base_indices = [self.fabric_joint_names.index(name) for name in self.base_joint_names]
        self._has_base_controller = len(self.base_indices) == 3

        self._owns_simulation_app = simulation_app is None
        if simulation_app is None:
            from isaaclab.sim.simulation_cfg import SimulationCfg

            from fabrics_sim.utils.isaaclab_launcher import launch_isaaclab_app

            launcher_args = SimpleNamespace(
                device=device,
                visualizer=["kit"] if self.viewer_enabled else ["none"],
            )
            if physics_cfg is None:
                launcher_args.physics = "physx"
            self.simulation_app = launch_isaaclab_app(
                launcher_args, SimulationCfg(physics=physics_cfg, device=device)
            )
        else:
            self.simulation_app = simulation_app

        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg

        from fabrics_sim.visualization.isaaclab_envs import (
            articulation_root_suffix,
            replicate_cloned_env_physics,
            spawn_cloned_robot_envs,
        )
        from fabrics_sim.visualization.usd_initial_state import initial_joint_positions_from_stage

        sim_cfg = self.simulation_app.sim_cfg.replace(dt=self._physics_dt, device=device)
        if physics_cfg is not None:
            sim_cfg.physics = physics_cfg
        sim_cfg.render_interval = 1
        sim_cfg.gravity = (0.0, 0.0, 0.0) if self.mode == "kinematics" else (0.0, 0.0, -9.81)
        self._context_manager = sim_utils.build_simulation_context(
            create_new_stage=True,
            sim_cfg=sim_cfg,
            add_ground_plane=False,
            add_lighting=False,
        )
        self.simulation_context = self._context_manager.__enter__()
        self.world = SimpleNamespace(stage=self.simulation_context.stage)
        stage = self.world.stage

        light_cfg = sim_utils.DomeLightCfg(intensity=1000.0)
        light_cfg.func("/World/DomeLight", light_cfg)

        robot_local_position = torch.tensor(
            [0.0, 0.0, float(vertical_offset)], device=device, dtype=torch.float32
        )
        if self.root_mode == "floating":
            robot_local_position[2] += 0.05

        env_info = spawn_cloned_robot_envs(
            self.simulation_context,
            usd_path=usd_path,
            batch_size=self.batch_size,
            device=device,
            local_position=robot_local_position,
            spacing=spacing,
            variants=variants,
        )
        self.env_origins = env_info.env_origins
        self.robot_local_position = env_info.local_position
        self.robot_base_positions = env_info.robot_base_positions
        root_suffix, _root_path = articulation_root_suffix(
            stage,
            env_info.source_robot_path,
            preferred_leaf_name=("base_fixture_world_joint" if self.root_mode == "fixed" else None),
        )

        self.object_handles = [[] for _ in range(self.batch_size)]
        self.world_objects = []
        initial_object_poses = []
        if world_model is not None and len(world_model.get_object_names()) > 0:
            initial_object_poses = self._add_world_objects(world_model)
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

        self.robot = Articulation(
            ArticulationCfg(
                prim_path=env_info.articulation_prim_path,
                articulation_root_prim_path=root_suffix,
                spawn=None,
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(0.0, 0.0, 0.0),
                    rot=(0.0, 0.0, 0.0, 1.0),
                    joint_pos=initial_joint_positions_from_stage(stage, env_info.source_robot_path),
                    joint_vel={".*": 0.0},
                ),
                soft_joint_pos_limit_factor=1.0,
                actuators={
                    "all": ImplicitActuatorCfg(
                        joint_names_expr=[".*"],
                        stiffness=None,
                        damping=None,
                    )
                },
            )
        )
        replicate_cloned_env_physics(self.simulation_context, env_info)
        if self._filter_inter_robot_collisions:
            self._apply_inter_robot_collision_filter(stage, env_info)
        if self._wheel_friction is not None:
            self._bind_wheel_friction_material(stage)
        self.simulation_context.reset()
        self.robot.reset()
        for body, poses in zip(self.world_objects, initial_object_poses, strict=True):
            body.write_root_pose_to_sim_index(root_pose=poses)
            for env_id in range(self.batch_size):
                self.object_handles[env_id].append(_RigidObjectPoseHandle(body, env_id))
        self.robots_view = self.robot

        self.joint_indices = articulation_joint_indices(
            self.fabric_joint_names, list(self.robot.joint_names), self.base_joint_names
        )
        self._wrench_body_ids = [0]
        self._zero_joint_velocity = torch.zeros(
            self.batch_size,
            len(self.robot.joint_names),
            device=self.device,
            dtype=torch.float32,
        )
        self._zero_joint_effort = torch.zeros_like(self._zero_joint_velocity)
        self._zero_root_velocity = torch.zeros(
            self.batch_size, 6, device=self.device, dtype=torch.float32
        )
        self._fixed_root_state = torch.zeros(
            self.batch_size, 13, device=self.device, dtype=torch.float32
        )
        self._fixed_root_state[:, :3] = self.robot_base_positions
        self._fixed_root_state[:, 6] = 1.0

        # Simulation warmup advances physics; actuator reset does not restore q/qd.
        self._reset_articulation_state(
            self.robot.data.default_joint_pos.torch, self._zero_joint_velocity
        )

        if self._num_spheres:
            self.add_robot_spheres(sphere_radii)
        self._subscribe_to_keyboard()

    def _subscribe_to_keyboard(self) -> None:
        if (
            not self.viewer_enabled
            or "kit" not in self.simulation_context.resolve_visualizer_types()
        ):
            return
        from omni.kit.app import get_app

        # Headless Kit rendering does not load the optional window extension.
        if not get_app().get_extension_manager().is_extension_enabled("omni.appwindow"):
            return
        import carb.input
        import omni.appwindow

        self._input_interface = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._keyboard_subscription = self._input_interface.subscribe_to_keyboard_events(
            self._keyboard, self._on_keyboard_event
        )

    def _add_world_objects(self, world_model: "WorldMeshesModel") -> list[torch.Tensor]:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg

        initial_poses = []
        for obj_id, name in enumerate(world_model.get_object_names()):
            poses = torch.stack(
                [
                    world_model.get_object_transform(name, env_index=env_id)
                    for env_id in range(self.batch_size)
                ]
            ).to(self.device)
            scale = world_model.get_object_scaling(name)
            for env_id, pose in enumerate(poses):
                position = pose[:3].detach().to(self.device) + self.robot_local_position
                cfg = sim_utils.CuboidCfg(
                    size=_to_float_tuple(scale.detach().to(self.device)),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        disable_gravity=True,
                        kinematic_enabled=True,
                    ),
                )
                prim_path = f"/World/envs/env_{env_id}/Object_{obj_id + 1}"
                cfg.func(
                    prim_path,
                    cfg,
                    translation=_to_float_tuple(position),
                    orientation=_to_float_tuple(pose[3:7].detach().to(self.device)),
                )
            body = RigidObject(
                RigidObjectCfg(prim_path=f"/World/envs/env_.*/Object_{obj_id + 1}", spawn=None)
            )
            self.world_objects.append(body)
            poses[:, :3] += self.robot_base_positions
            initial_poses.append(poses)
        return initial_poses

    def _to_torch(self, value):
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(value, device=self.device, dtype=torch.float32)

    def reset_to(self, joint_positions, joint_velocities):
        q = self._to_torch(joint_positions)
        qd = self._to_torch(joint_velocities)
        usd_q = q[:, self.joint_indices]
        usd_qd = qd[:, self.joint_indices]
        self._reset_articulation_state(usd_q, usd_qd)
        if self.root_mode == "floating" and self._has_base_controller:
            self.set_mobile_base_joints(self.base_indices, q)

    def _reset_articulation_state(self, usd_q: torch.Tensor, usd_qd: torch.Tensor) -> None:
        if self.root_mode == "floating":
            self.robot.write_root_link_state_to_sim(self._fixed_root_state)
        self.robot.write_joint_state_to_sim(usd_q, usd_qd)
        self.robot.actuators.target_command.set_position_index(value=usd_q)
        self.robot.actuators.target_command.set_velocity_index(value=usd_qd)
        self.robot.write_data_to_sim()
        self.robot.update(self._physics_dt)

    def _write_kinematic_state(
        self, joint_position, mapped_pos, mapped_vel, base_joint_indices=None
    ):
        self.robot.write_root_link_state_to_sim(self._fixed_root_state)
        self.robot.write_root_velocity_to_sim(self._zero_root_velocity)
        if self.root_mode == "floating" and base_joint_indices:
            self.set_mobile_base_joints(base_joint_indices, joint_position)
        self.robot.write_joint_state_to_sim(mapped_pos, mapped_vel)
        self.robot.actuators.target_command.set_position_index(value=mapped_pos)
        self.robot.actuators.target_command.set_velocity_index(value=mapped_vel)
        self.robot.write_data_to_sim()

    def step(
        self,
        joint_position_targets,
        joint_velocity_targets,
        base_world_velocity_targets=None,
        extra_joint_effort=None,
        render=True,
    ):
        q = self._to_torch(joint_position_targets)
        if joint_velocity_targets is None:
            qd = torch.zeros_like(q)
        else:
            qd = self._to_torch(joint_velocity_targets)
        if self.mode == "kinematics":
            self.reset_to(q, qd)
            if render:
                self.render_frame()
            return
        self.robot.actuators.target_command.set_position_index(value=q[:, self.joint_indices])
        self.robot.actuators.target_command.set_velocity_index(value=qd[:, self.joint_indices])
        if extra_joint_effort is not None:
            tau = self._to_torch(extra_joint_effort)[:, self.joint_indices]
            self.robot.actuators.target_command.set_effort_index(value=tau)
        else:
            self.robot.actuators.target_command.set_effort_index(value=self._zero_joint_effort)

        if self._has_base_controller:
            if base_world_velocity_targets is None:
                raise ValueError("base_world_velocity_targets is required")
            cmd = self._to_torch(base_world_velocity_targets)
        else:
            cmd = None

        for substep in range(self._substeps_per_control):
            if cmd is not None:
                root_vel = self.robot.data.root_state_w[:, 7:13]
                force = torch.zeros(self.batch_size, 3, device=self.device)
                torque = torch.zeros(self.batch_size, 3, device=self.device)
                force[:, :2] = self.base_pd_kv_lin * (cmd[:, :2] - root_vel[:, :2])
                torque[:, 2] = self.base_pd_kv_ang * (cmd[:, 2] - root_vel[:, 5])
                force_limit = getattr(self, "_base_force_limit", None)
                if force_limit is not None:
                    # Bounding the force bounds the overturning moment directly;
                    # lowering the gain would not, since the transient's angular
                    # impulse is independent of it.
                    magnitude = torch.linalg.norm(force[:, :2], dim=-1, keepdim=True)
                    scale = (force_limit / magnitude.clamp(min=1e-9)).clamp(max=1.0)
                    force[:, :2] = force[:, :2] * scale
                wrench_kwargs = {}
                if getattr(self, "base_force_at_contacts", False):
                    # World application point: root x/y, root z minus the drop to
                    # the wheel contact plane (not a body-frame offset).
                    positions = self.robot.data.root_state_w[:, :3].clone()
                    positions[:, 2] -= self._wheel_contact_drop
                    wrench_kwargs["positions"] = positions[:, None, :]
                self.robot.permanent_wrench_composer.set_forces_and_torques(
                    forces=force[:, None, :],
                    torques=torque[:, None, :],
                    body_ids=self._wrench_body_ids,
                    is_global=True,
                    **wrench_kwargs,
                )
            # PhysX consumes and clears applied effort/wrenches at each substep.
            self.robot.write_data_to_sim()
            self.simulation_context.step(
                render=bool(render) and substep == self._substeps_per_control - 1
            )
            self.robot.update(self._physics_dt)

    def render(
        self,
        joint_position,
        joint_velocity=None,
        sphere_position=None,
        target_pose=None,
        current_pose=None,
        target_poses=None,
        current_poses=None,
        signed_distances=None,
        base_joint_indices=None,
        poses_are_world=False,
    ):
        """Render a kinematic fabric state using the Isaac Lab env runtime."""
        if self.mode != "kinematics":
            self.step(joint_position, joint_velocity, render=True)
            return
        joint_position = self._to_torch(joint_position)
        if joint_velocity is None:
            mapped_vel = self._zero_joint_velocity
        else:
            joint_velocity = self._to_torch(joint_velocity)
            mapped_vel = joint_velocity[:, self.joint_indices].contiguous()
        mapped_pos = joint_position[:, self.joint_indices].contiguous()

        self._write_kinematic_state(joint_position, mapped_pos, mapped_vel, base_joint_indices)
        self.simulation_context.step(render=False)
        self.robot.update(self._physics_dt)
        self._write_kinematic_state(joint_position, mapped_pos, mapped_vel, base_joint_indices)

        self.update_debug_markers(
            sphere_position=sphere_position,
            target_pose=target_pose,
            current_pose=current_pose,
            target_poses=target_poses,
            current_poses=current_poses,
            signed_distances=signed_distances,
            poses_are_world=poses_are_world,
        )
        self.render_frame()

    def update_debug_markers(
        self,
        sphere_position=None,
        target_pose=None,
        current_pose=None,
        target_poses=None,
        current_poses=None,
        signed_distances=None,
        poses_are_world=False,
    ):
        """Update fabric debug markers without stepping or rendering."""
        if sphere_position is not None and self._num_spheres:
            sphere_world_pos = self.root_space_points_to_world(sphere_position, self._num_spheres)
            self.set_robot_sphere_position(sphere_world_pos.reshape(-1, 3))

        if self._frame_markers is not None:
            if target_poses is not None and current_poses is not None:
                for k, arm_name in enumerate(target_poses.keys()):
                    self.update_coordinate_frames(
                        2 * k, target_poses[arm_name], poses_are_world=poses_are_world
                    )
                    if arm_name in current_poses:
                        self.update_coordinate_frames(
                            2 * k + 1, current_poses[arm_name], poses_are_world=poses_are_world
                        )
            else:
                if target_pose is not None:
                    self.update_coordinate_frames(0, target_pose, poses_are_world=poses_are_world)
                if current_pose is not None:
                    self.update_coordinate_frames(1, current_pose, poses_are_world=poses_are_world)

        if signed_distances is not None and self._num_spheres:
            self.update_sphere_colors(signed_distances)

    def render_frame(self):
        if self.viewer_enabled:
            self.simulation_context.render()

    def should_exit(self) -> bool:
        if self._exit_requested or not self.simulation_app.is_running():
            return True
        return self.viewer_enabled and not any(
            viewer.is_running() for viewer in self.simulation_context.visualizers
        )

    def _on_keyboard_event(self, event: "carb.input.KeyboardEvent") -> bool:
        import carb.input

        if (
            event.type == carb.input.KeyboardEventType.KEY_PRESS
            and event.input == carb.input.KeyboardInput.ESCAPE
        ):
            self._exit_requested = True
        return True

    def get_root_positions(self):
        return self.robot.data.root_state_w[:, :3]

    def get_root_state(self):
        """World-frame articulation root state, (batch, 13):
        [pos(3), quat xyzw(4), lin_vel(3), ang_vel(3)]."""
        return self.robot.data.root_state_w

    def find_body_ids(self, name_regex):
        """Articulation body ids and names matching a regex."""
        return self.robot.find_bodies(name_regex)

    def set_collider_friction(self, static_friction, dynamic_friction):
        """Set friction on every robot collider shape.

        The composed robot physics USDs author no physics material, so the
        shapes otherwise ride the scene default — near-frictionless feet make
        a standing floating-base robot skate out from under itself.
        """
        import warp as wp

        view = self.robot.root_physx_view
        materials = wp.to_torch(view.get_material_properties())
        materials[..., 0] = static_friction
        materials[..., 1] = dynamic_friction
        env_ids = torch.arange(self.batch_size, device="cpu", dtype=torch.int32)
        view.set_material_properties(
            wp.from_torch(materials, dtype=wp.float32), wp.from_torch(env_ids, dtype=wp.int32)
        )

    def scale_joint_drive_gains(self, joint_name_regex, stiffness_scale, damping_scale):
        """Scale the PD drive gains of matching joints in-sim.

        Multiplies the USD-authored stiffness/damping, so relative per-joint
        tuning is preserved. Returns the matched joint names.
        """
        joint_ids, joint_names = self.robot.find_joints(joint_name_regex)
        if not joint_ids:
            raise ValueError(f"scale_joint_drive_gains: no joints match {joint_name_regex!r}")
        stiffness = self.robot.data.joint_stiffness[:, joint_ids] * stiffness_scale
        damping = self.robot.data.joint_damping[:, joint_ids] * damping_scale
        self.robot.write_joint_stiffness_to_sim(stiffness, joint_ids=joint_ids)
        self.robot.write_joint_damping_to_sim(damping, joint_ids=joint_ids)
        return joint_names

    def apply_external_forces(self, body_ids, forces):
        """Persistent world-frame external forces on the given bodies.

        Forces stay applied every physics substep until the next call for the
        same body_ids (pass zeros to clear). forces: (batch, len(body_ids), 3).
        """
        self.robot.permanent_wrench_composer.set_forces_and_torques(
            forces=forces,
            torques=torch.zeros_like(forces),
            body_ids=body_ids,
            is_global=True,
        )

    def set_mobile_base_joints(self, base_joint_indices, joint_position):
        if base_joint_indices is None:
            return
        modeled = [index in self.joint_indices for index in base_joint_indices]
        if all(modeled):
            return
        if any(modeled):
            raise ValueError("Mobile base joints must all be modeled or all be virtual")
        x_idx, y_idx, yaw_idx = base_joint_indices
        root_state = self._fixed_root_state.clone()
        root_state[:, 0] += joint_position[:, x_idx]
        root_state[:, 1] += joint_position[:, y_idx]
        half_yaw = joint_position[:, yaw_idx] * 0.5
        root_state[:, 3:7] = 0.0
        root_state[:, 5] = torch.sin(half_yaw)
        root_state[:, 6] = torch.cos(half_yaw)
        self.robot.write_root_link_state_to_sim(root_state)

    def get_chassis_state(self):
        root_state = self.robot.data.root_state_w
        pose = root_state[:, :7].clone()
        pose[:, :3] -= self.robot_base_positions
        return pose, root_state[:, 7:13]

    def get_root_tilt(self):
        """Angle between the root body's z axis and world up, (batch,) rad.

        Uses the same quaternion layout as :meth:`get_joint_state` (x, y, z, w
        in root_state_w[:, 3:7]): the world z component of the body z axis is
        ``1 - 2 (x^2 + y^2)``.
        """
        quat = self.robot.data.root_state_w[:, 3:7]
        up_z = 1.0 - 2.0 * (quat[:, 0] * quat[:, 0] + quat[:, 1] * quat[:, 1])
        return torch.acos(up_z.clamp(-1.0, 1.0))

    def set_base_force_limit(self, base_force_limit):
        """Set the horizontal chassis-wrench cap: None, a scalar (N), or a
        (batch,) / (batch, 1) tensor of per-environment caps."""
        if base_force_limit is None:
            self._base_force_limit = None
            return
        limit = torch.as_tensor(base_force_limit, device=self.device, dtype=torch.float32)
        if limit.dim() == 0:
            limit = limit.expand(self.batch_size)
        if limit.numel() != self.batch_size:
            raise ValueError(
                f"base_force_limit needs one value or {self.batch_size}, got {tuple(limit.shape)}")
        if not torch.isfinite(limit).all() or (limit <= 0).any():
            raise ValueError("base_force_limit must be finite and positive")
        self._base_force_limit = limit.reshape(self.batch_size, 1).clone()

    def get_total_masses(self):
        """Per-environment articulation mass (kg), summed over bodies from the
        PhysX view (the values the simulator actually integrates)."""
        import warp as wp

        masses = wp.to_torch(self.robot.root_physx_view.get_masses())
        return masses.to(self.device).reshape(self.batch_size, -1).sum(dim=1)

    def _bind_wheel_friction_material(self, stage):
        """Bind a physics material (friction = wheel_friction, combine min) to
        every collider under /World/envs whose name contains wheel_shape_name."""
        from pxr import PhysxSchema, UsdPhysics, UsdShade

        material_path = "/World/Physics/WheelFrictionMaterial"
        material = UsdShade.Material.Define(stage, material_path)
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr().Set(self._wheel_friction)
        physics_material.CreateDynamicFrictionAttr().Set(self._wheel_friction)
        physics_material.CreateRestitutionAttr().Set(0.0)
        physx_material = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        physx_material.CreateFrictionCombineModeAttr().Set("min")
        bound = []
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if not path.startswith("/World/envs/") or self._wheel_shape_name not in prim.GetName():
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.strongerThanDescendants, "physics")
            bound.append(path)
        if len(bound) < self.batch_size:
            raise RuntimeError(
                f"wheel_friction: found {len(bound)} colliders named *{self._wheel_shape_name}* "
                f"under /World/envs for {self.batch_size} environments")
        self.wheel_collider_count = len(bound)

    def _apply_inter_robot_collision_filter(self, stage, env_info):
        """One PhysX collision group per environment (inverted filtering, as
        Isaac Lab's cloner does for scenes): each env's group collides with
        itself and with the global group holding the ground plane only. Must
        run before the first simulation reset."""
        from isaaclab import cloner
        from pxr import UsdPhysics

        scene_paths = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(scene_paths) != 1:
            raise RuntimeError(
                f"expected exactly one UsdPhysics.Scene to attach collision groups to, found {scene_paths}")
        env_paths = [f"/World/envs/env_{i}" for i in range(self.batch_size)]
        missing = [path for path in env_paths if not stage.GetPrimAtPath(path).IsValid()]
        if missing:
            raise RuntimeError(f"environment prims not found for collision filtering: {missing[:3]}")
        ground = "/World/defaultGroundPlane"
        if not stage.GetPrimAtPath(ground).IsValid():
            raise RuntimeError(f"ground plane {ground} not found; it must exist before collision filtering")
        cloner.filter_collisions(stage, scene_paths[0], "/World/collisions", env_paths, [ground])

    def get_joint_state(self):
        usd_q = self.robot.data.joint_pos.torch
        usd_qd = self.robot.data.joint_vel.torch
        q = torch.zeros(self.batch_size, len(self.fabric_joint_names), device=self.device)
        qd = torch.zeros_like(q)
        q[:, self.joint_indices] = usd_q
        qd[:, self.joint_indices] = usd_qd
        if self._has_base_controller and not all(
            index in self.joint_indices for index in self.base_indices
        ):
            pose, twist = self.get_chassis_state()
            bx, by, byaw = self.base_indices
            q[:, bx] = pose[:, 0]
            q[:, by] = pose[:, 1]
            x, y, z, w = pose[:, 3], pose[:, 4], pose[:, 5], pose[:, 6]
            q[:, byaw] = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            qd[:, bx] = twist[:, 0]
            qd[:, by] = twist[:, 1]
            qd[:, byaw] = twist[:, 5]
        return q, qd

    def add_robot_spheres(self, sphere_radii):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        # Bins 0..14 ramp green->red over the proximity range; the LAST bin is
        # reserved for actual penetration (distance < 0) and rendered magenta
        # so contact is visually unmistakable from "close but managed".
        color_bins = 16
        markers = {}
        for idx in range(color_bins - 1):
            t = idx / float(color_bins - 2)
            markers[f"sphere_{idx:02d}"] = sim_utils.SphereCfg(
                radius=1.0,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(t, 1.0 - t, 0.0)),
            )
        markers[f"sphere_{color_bins - 1:02d}"] = sim_utils.SphereCfg(
            radius=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 1.0)),
        )
        cfg = VisualizationMarkersCfg(
            prim_path="/World/KinematicSphereMarkers",
            markers=markers,
        )
        self.robot_sphere_view = VisualizationMarkers(cfg)
        radii = _to_numpy(sphere_radii)
        scales = np.repeat(radii[None, :, None], self.batch_size, axis=0)
        self._sphere_scales = np.repeat(scales.reshape(-1, 1), 3, axis=1).astype(np.float32)
        self._sphere_positions = np.zeros((self.batch_size * len(radii), 3), dtype=np.float32)
        self._sphere_marker_indices = np.zeros(self.batch_size * len(radii), dtype=np.int32)
        self._sphere_color_bins = color_bins
        self.robot_sphere_view.visualize(
            translations=self._sphere_positions,
            scales=self._sphere_scales,
            marker_indices=self._sphere_marker_indices,
        )

    def set_robot_sphere_position(self, sphere_position):
        if not hasattr(self, "robot_sphere_view"):
            return
        positions = _to_numpy(sphere_position).reshape(-1, 3)
        self._sphere_positions = positions
        self.robot_sphere_view.visualize(translations=self._sphere_positions)

    set_sphere_positions = set_robot_sphere_position

    def update_sphere_colors(self, signed_distances, engage_depth=0.1):
        if not hasattr(self, "robot_sphere_view"):
            return
        marker_indices = _marker_indices_from_distances(
            signed_distances, self._sphere_color_bins, engage_depth
        )
        if np.array_equal(marker_indices, self._sphere_marker_indices):
            return
        self._sphere_marker_indices = marker_indices
        self.robot_sphere_view.visualize(marker_indices=self._sphere_marker_indices)

    def add_coordinate_frames(self, num_frames_per_robot=2, num_arms=1):
        from isaaclab.markers import VisualizationMarkers
        from isaaclab.markers.config import FRAME_MARKER_CFG

        total_frames = int(num_frames_per_robot) * int(num_arms)
        cfg = FRAME_MARKER_CFG.replace(prim_path="/World/PoseFrameMarkers")
        self._frame_markers = VisualizationMarkers(cfg)
        self._frames_per_env = total_frames
        self._frame_count = self.batch_size * total_frames
        self._frame_translations = np.zeros((self._frame_count, 3), dtype=np.float32)
        self._frame_orientations = np.zeros((self._frame_count, 4), dtype=np.float32)
        self._frame_orientations[:, 3] = 1.0
        self._frame_scales = np.full((self._frame_count, 3), 0.3, dtype=np.float32)
        self._frame_marker_indices = np.zeros(self._frame_count, dtype=np.int32)
        self._frame_env_indices = (
            np.arange(self.batch_size, dtype=np.int64)[:, None] * self._frames_per_env
            + np.arange(self._frames_per_env, dtype=np.int64)[None, :]
        )
        self._frame_markers_visible = False
        self._frame_markers.visualize(
            translations=self._frame_translations,
            orientations=self._frame_orientations,
            scales=self._frame_scales,
            marker_indices=self._frame_marker_indices,
        )
        self._frame_markers.set_visibility(False)

    @staticmethod
    def _quat_xyzw_to_matrix(q):
        x, y, z, w = q.unbind(-1)
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return torch.stack(
            [
                torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1),
                torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1),
                torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1),
            ],
            dim=-2,
        )

    def root_space_frames_to_world(self, origins, rot_matrices):
        origins = self._to_torch(origins)
        rot_matrices = self._to_torch(rot_matrices)
        if self.root_mode == "fixed":
            return origins + self.robot_base_positions, rot_matrices
        root_state = self.robot.data.root_state_w
        root_pos = root_state[:, :3]
        root_rot = self._quat_xyzw_to_matrix(root_state[:, 3:7])
        world_origins = root_pos + torch.bmm(root_rot, origins.unsqueeze(-1)).squeeze(-1)
        world_rot = torch.bmm(root_rot, rot_matrices)
        return world_origins, world_rot

    def root_space_points_to_world(self, points, num_spheres):
        points = self._to_torch(points).reshape(self.batch_size, num_spheres, 3)
        if self.root_mode == "fixed":
            return (points + self.robot_base_positions[:, None, :]).reshape(-1, 3)
        root_state = self.robot.data.root_state_w
        root_pos = root_state[:, :3]
        root_rot = self._quat_xyzw_to_matrix(root_state[:, 3:7])
        world = root_pos[:, None, :] + torch.bmm(root_rot, points.transpose(1, 2)).transpose(1, 2)
        return world.reshape(-1, 3)

    def _update_frame_marker(self, frame_index, translations, rotation_matrices):
        from isaaclab.utils.math import quat_from_matrix

        env_indices = self._frame_env_indices[:, int(frame_index)]
        self._frame_translations[env_indices] = (
            translations.detach().cpu().numpy().astype(np.float32)
        )
        self._frame_orientations[env_indices] = (
            quat_from_matrix(rotation_matrices).detach().cpu().numpy().astype(np.float32)
        )
        if not self._frame_markers_visible:
            self._frame_markers.set_visibility(True)
            self._frame_markers_visible = True
        self._frame_markers.visualize(
            translations=self._frame_translations,
            orientations=self._frame_orientations,
            scales=self._frame_scales,
            marker_indices=self._frame_marker_indices,
        )

    def update_coordinate_frames(self, frame_index, poses, poses_are_world=False):
        from fabrics_sim.utils.rotation_utils import euler_to_matrix

        if self._frame_markers is None:
            return
        poses = self._to_torch(poses)
        if poses.shape[-1] == 6:
            origins = poses[:, :3]
            rot_matrices = euler_to_matrix(poses[:, 3:])
        elif poses.shape[-1] == 4 and poses.shape[-2] == 4:
            origins = poses[:, :3, 3]
            rot_matrices = poses[:, :3, :3]
        else:
            raise ValueError(f"Expected poses with shape (N, 6) or (N, 4, 4), got {poses.shape}")
        if not poses_are_world:
            origins, rot_matrices = self.root_space_frames_to_world(origins, rot_matrices)
        self._update_frame_marker(frame_index, origins, rot_matrices)

    def hide_coordinate_frames(self):
        if self._frame_markers is not None:
            self._frame_markers.set_visibility(False)
            self._frame_markers_visible = False

    def close(self):
        if self._keyboard_subscription is not None:
            self._input_interface.unsubscribe_to_keyboard_events(
                self._keyboard, self._keyboard_subscription
            )
            self._keyboard_subscription = None
        try:
            self._context_manager.__exit__(None, None, None)
        finally:
            if self._owns_simulation_app and self.simulation_app is not None:
                self.simulation_app.close()
