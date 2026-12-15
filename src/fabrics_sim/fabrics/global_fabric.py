# Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import math
import os
from collections.abc import Mapping

import torch
import warp as wp
import yaml

from fabrics_sim.energy.euclidean_energy import EuclideanEnergy
from fabrics_sim.fabric_terms.attractor import Attractor
from fabrics_sim.fabric_terms.body_sphere_3d_repulsion import (
    BaseFabricRepulsion,
    RootSpaceBodySphereRepulsion,
)
from fabrics_sim.fabric_terms.joint_limit_repulsion import JointLimitRepulsion
from fabrics_sim.fabric_terms.spring_attractor import SpringAttractor
from fabrics_sim.fabrics.fabric import BaseFabric
from fabrics_sim.taskmaps.identity import IdentityMap
from fabrics_sim.taskmaps.lower_joint_limit import LowerJointLimitMap
from fabrics_sim.taskmaps.point_to_line_taskmap import PointToLineTaskMap
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotFrameOriginsTaskMap
from fabrics_sim.taskmaps.slice_taskmap import SliceMap
from fabrics_sim.taskmaps.upper_joint_limit import UpperJointLimitMap
from fabrics_sim.utils.collision_rules import resolve_collision_rules
from fabrics_sim.utils.path_utils import get_robot_config_path
from fabrics_sim.utils.rotation_utils import (
    euler_to_matrix,
    matrix_to_euler,
    matrix_to_quaternion,
)
from fabrics_sim.utils.urdf_utils import (
    build_children_map_from_joints,
    build_children_map_from_urdf,
    build_link_to_body_part,
    get_parent_link_for_sphere,
)
from fabrics_sim.utils.usd_variants import merge_usd_variants


class GlobalFabric(BaseFabric):
    """
    A config-driven fabric that supports multiple robots through a single class.
    Robot structure (arms, hands, heads, legs, mobile bases, torsos) is declared
    in a robot config YAML. The fabric params YAML provides the tuning parameters.

    Supported action modes:
        - "cspace_pos": All body parts controlled via cspace targets
        - "arm_pose_other_cspace_pos": Arms via palm pose, hands/others via cspace
        - "arm_pose_other_torque": Arms via palm pose, hands/others via torque
        - "torque": Direct torque commands on all joints

    All code paths in set_features() are unconditional for CUDA graph capture.
    Action mode switching is handled by pre-allocated toggle tensors.
    """

    @staticmethod
    def load_merged_params(robot_params_filename, base_params_filename=None):
        """Load fabric parameters with recursive shared-to-robot precedence.

        Args:
            robot_params_filename: Final robot-specific override filename.
            base_params_filename: Optional intermediate robot-specific base
                filename.

        Returns:
            Parameters merged in shared, base, then robot order. Dictionaries
            merge recursively; later non-dictionary values, including lists,
            replace earlier values.
        """
        from fabrics_sim.utils.path_utils import get_params_path
        params_dir = get_params_path()

        # Load shared params
        # encoding='utf-8' is required: these YAMLs contain non-ASCII bytes
        # (e.g. an em-dash), and OSMO containers can default Python's open()
        # to ASCII, which crashes with UnicodeDecodeError at graph build.
        with open(os.path.join(params_dir, 'global_fabric_params.yaml'), 'r', encoding='utf-8') as f:
            shared = yaml.safe_load(f)['fabric_params']

        # Deep merge: robot-specific overrides shared
        def _deep_merge(base, override):
            for k, v in override.items():
                if k in base and isinstance(base[k], dict) and isinstance(v, dict):
                    _deep_merge(base[k], v)
                else:
                    base[k] = v
            return base

        if base_params_filename is not None:
            with open(os.path.join(params_dir, base_params_filename), 'r', encoding='utf-8') as f:
                base_params = yaml.safe_load(f)['fabric_params']
            _deep_merge(shared, base_params)

        with open(os.path.join(params_dir, robot_params_filename), 'r', encoding='utf-8') as f:
            robot = yaml.safe_load(f)['fabric_params']
        return _deep_merge(shared, robot)

    @staticmethod
    def _configured_joint_order(body_parts):
        """Return the public cspace order declared by the robot config."""
        joint_names = []
        seen = set()
        for bp in body_parts:
            for joint_name in bp.get('joint_names', []):
                if joint_name in seen:
                    raise ValueError(
                        f"Joint {joint_name!r} appears in more than one body "
                        "part; public cspace order would be ambiguous.")
                seen.add(joint_name)
                joint_names.append(joint_name)
        return joint_names

    def _apply_public_joint_order(self, desired_joint_names):
        """Reorder public fabric metadata without changing parser internals.

        USD traversal can produce a different cspace order than the legacy URDF
        traversal. The fabric's public q/action/default vectors should follow
        the robot config order; taskmaps already receive ``fabric_cspace_names``
        and reorder into their parser-local order internally.
        """
        if not desired_joint_names or list(self.joint_names) == desired_joint_names:
            return
        current = list(self.joint_names)
        if set(current) != set(desired_joint_names):
            missing = sorted(set(desired_joint_names) - set(current))
            extra = sorted(set(current) - set(desired_joint_names))
            raise ValueError(
                "Configured joint order does not match parsed robot joints. "
                f"Missing from model: {missing}; extra in model: {extra}")

        old_index_by_name = {name: i for i, name in enumerate(current)}
        new_index_by_old = {
            old_index_by_name[name]: new_i
            for new_i, name in enumerate(desired_joint_names)
        }

        old_child_links = list(getattr(self, '_joint_child_links', []))
        old_meta_by_name = {jm.name: jm for jm in getattr(self, 'joints_meta', [])}

        self.joint_names = list(desired_joint_names)
        info = self._mimic_info
        info['indep_joint_names'] = list(desired_joint_names)
        info['indep_to_full'] = [
            info['indep_to_full'][old_index_by_name[name]]
            for name in desired_joint_names
        ]
        info['full_to_indep'] = [
            new_index_by_old[index] if index >= 0 else -1
            for index in info['full_to_indep']
        ]
        self._expand_T = None
        self._expand_b = None
        if old_child_links:
            self._joint_child_links = [
                old_child_links[old_index_by_name[name]]
                for name in desired_joint_names
            ]
        if old_meta_by_name:
            self.joints_meta = [
                old_meta_by_name[name] for name in desired_joint_names
            ]

        if hasattr(self, '_link_to_cspace_index'):
            self._link_to_cspace_index = {
                link: new_index_by_old[old_idx]
                for link, old_idx in self._link_to_cspace_index.items()
                if old_idx in new_index_by_old
            }

    def __init__(self, robot_config_filename, batch_size, device, timestep,
                 graph_capturable=True, inverse_impl="ldu",
                 robot_config_overrides=None, fabric_param_overrides=None,
                 *, include_collisions: bool = True, cspace_only: bool = False,
                 collision_avoidance: dict[str, bool] | None = None):
        """
        :param robot_config_filename: str, filename of the robot config YAML
                                      (looked up in src/fabrics_sim/robot_configs/)
        :param batch_size: int, number of parallel environments
        :param device: str, CUDA device (e.g. 'cuda:0')
        :param timestep: float, simulation timestep
        :param graph_capturable: bool, whether to make fabric graph-capturable
        :param inverse_impl: str, captured-path mass-matrix inverse method
            ('ldu' (default; PD, non-symmetric ok) | 'cholesky' |
            'gauss_jordan'). See math_utils.inverse_metric.
        :param cspace_only: omit palm taskmaps for joint-target callers; body-sphere
            repulsion and joint limits remain enabled.
        :param collision_avoidance: setup-time body-part switches. Omitted parts
            remain enabled. False excludes that part's spheres from world avoidance
            and every incident self-collision pair; physical/visual geometry stays intact.
        :param include_collisions: include collision and visual geometry in self.model.
            False requires Newton; authored inertials remain, while geometry-derived
            mass/inertia is omitted. Collision-avoidance task maps are independent.
        :param robot_config_overrides: dict | None, top-level robot-config keys
            replacing the YAML values before the fabric is built
        :param fabric_param_overrides: dict | None, fabric-param overrides
            applied before construct_fabric. A dict value merges into the
            YAML block of the same key (e.g. {'cspace_damping': {'gain': 5.0}}
            keeps the block's other entries); any other value
            replaces the key outright. Experimental `discrete_energization=True`
            corrects finite-step geometric energy for cspace_only callers using
            the displacement integrator. It leaves forcing/avoidance enabled but
            is not a hard collision or acceleration bound; defaults remain off.
        """
        if collision_avoidance is not None and not isinstance(collision_avoidance, Mapping):
            raise TypeError("collision_avoidance must map body-part names to booleans")
        self._collision_avoidance = (
            dict(collision_avoidance) if collision_avoidance is not None else {}
        )
        if any(not isinstance(name, str) for name in self._collision_avoidance):
            raise TypeError("collision_avoidance keys must be body-part names")
        if any(type(value) is not bool for value in self._collision_avoidance.values()):
            raise TypeError("collision_avoidance values must be booleans")
        self.cspace_only = cspace_only
        # Load robot config
        config_path = get_robot_config_path(robot_config_filename)
        with open(config_path, 'r', encoding='utf-8') as f:
            self._robot_config = yaml.safe_load(f)['robot']
        if robot_config_overrides:
            for key, value in robot_config_overrides.items():
                if key in ('usd_variants', 'kinematics_usd_variants', 'runtime_usd_variants'):
                    self._robot_config[key] = merge_usd_variants(self._robot_config.get(key), value)
                else:
                    self._robot_config[key] = value

        # Load shared global params, then merge robot-specific params on top
        fabric_params_filename = self._robot_config['fabric_params_filename']
        base_params_filename = self._robot_config.get('fabric_params_base_filename')
        merged_params = self.load_merged_params(fabric_params_filename, base_params_filename)
        if fabric_param_overrides:
            for key, value in fabric_param_overrides.items():
                if isinstance(value, dict) and isinstance(merged_params.get(key), dict):
                    merged_params[key].update(value)
                else:
                    merged_params[key] = value
        discrete_energization = merged_params.get('discrete_energization', False)
        if type(discrete_energization) is not bool:
            raise ValueError("discrete_energization must be a bool")
        if discrete_energization and not cspace_only:
            raise ValueError("discrete_energization requires cspace_only (constant joint-space energy)")
        super().__init__(device, batch_size, timestep, fabric_params_filename,
                         fabric_params=merged_params,
                         graph_capturable=graph_capturable,
                         inverse_impl=inverse_impl)

        # USD profiles define the kinematics, inertials, and task frames.
        # Legacy profiles explicitly declare URDF until they have a USD asset.
        self._kinematics_base_fixture_variant = self._robot_config.get(
            'kinematics_base_fixture_variant')
        self._kinematics_usd_variants = merge_usd_variants(
            self._robot_config.get('usd_variants'),
            self._robot_config.get('kinematics_usd_variants'))
        robot_dir_name = self._robot_config['robot_dir_name']
        robot_name = self._robot_config['robot_name']
        self.load_robot(robot_dir_name, robot_name, batch_size,
                        asset_tree=self._robot_config['asset_tree'],
                        kinematics_source=self._robot_config['kinematics_source'],
                        include_collisions=include_collisions)

        if self._robot_config['kinematics_source'] == 'usd':
            repulsion = self.fabric_params['body_repulsion']
            if 'collision_sphere_frames' in repulsion or 'collision_sphere_radii' in repulsion:
                raise ValueError("USD collision spheres must be authored in USD, not YAML overrides")
            if self._usd_collision_spheres is None:
                raise ValueError("USD robot is missing fabrics:collisionSpheres")
            repulsion['collision_sphere_frames'] = list(self._usd_collision_spheres)
            repulsion['collision_sphere_radii'] = list(self._usd_collision_spheres.values())

        configured_order = self._configured_joint_order(
            self._robot_config.get('body_parts', []))
        if configured_order:
            self._apply_public_joint_order(configured_order)

        # Parse body parts from config — resolve joint_names to joint_indices
        self._body_parts = self._robot_config['body_parts']
        fabric_joint_names = self.get_joint_names()
        for bp in self._body_parts:
            if 'joint_names' in bp:
                resolved = []
                for jn in bp['joint_names']:
                    if jn not in fabric_joint_names:
                        raise ValueError(
                            f"Body part '{bp['name']}': joint '{jn}' not found in "
                            f"fabric joint names. Available: {fabric_joint_names}")
                    resolved.append(fabric_joint_names.index(jn))
                bp['joint_indices'] = resolved
            elif 'joint_indices' not in bp:
                raise ValueError(
                    f"Body part '{bp['name']}': must specify 'joint_names' or 'joint_indices'")
        self._arm_parts = [] if cspace_only else [bp for bp in self._body_parts if bp['type'] == 'arm']
        self._cspace_parts = [bp for bp in self._body_parts if cspace_only or bp['type'] != 'arm']

        # Build default config
        self.default_config = torch.zeros(batch_size, self.num_joints, device=device)
        if 'default_config_deg' in self._robot_config:
            vals = torch.tensor(self._robot_config['default_config_deg'],
                                dtype=torch.float32, device=device)
            self.default_config[:] = torch.deg2rad(vals)
        elif 'default_config_rad' in self._robot_config:
            vals = torch.tensor(self._robot_config['default_config_rad'],
                                dtype=torch.float32, device=device)
            self.default_config[:] = vals

        # Pre-allocate joint torque tensors (fixed addresses for cuda graph)
        self.joint_torque = torch.zeros_like(self.default_config)
        self._zero_torque = torch.zeros_like(self.default_config)

        # Construct the fabric
        self.construct_fabric()

        # Pre-allocate toggle tensors for action mode switching
        self._toggles = {}
        for bp in self._arm_parts:
            self._toggles[bp['name'] + "_pose"] = torch.zeros(batch_size, 1, device=device)
            self._toggles[bp['name'] + "_cspace"] = torch.zeros(batch_size, 1, device=device)
            self._toggles[bp['name'] + "_geom_cspace"] = torch.zeros(batch_size, 1, device=device)
        for bp in self._cspace_parts:
            self._toggles[bp['name'] + "_cspace"] = torch.zeros(batch_size, 1, device=device)
            self._toggles[bp['name'] + "_geom_cspace"] = torch.zeros(batch_size, 1, device=device)
        self._toggles["torque"] = torch.zeros(batch_size, 1, device=device)

        # Pre-allocate default config slices per body part (fixed addresses for cuda graph)
        self._default_config_slices = {}
        self._body_part_indices = {}
        for bp in self._body_parts:
            name = bp['name']
            self._body_part_indices[name] = torch.tensor(bp['joint_indices'], device=device)
            self._default_config_slices[name] = self.default_config.index_select(1, self._body_part_indices[name])

        # Pre-allocate palm pose target tensors for each arm
        self._palm_transform_targets = {}
        self._native_palm_pose_targets = {}
        for bp in self._arm_parts:
            name = bp['name']
            self._palm_transform_targets[name] = torch.zeros(
                batch_size, 12, device=device)
            num_frames = len(bp['palm_control_point_frames'])
            self._native_palm_pose_targets[name] = torch.zeros(
                batch_size, num_frames * 3, device=device)

        # --- CUDA-graph hardening --------------------------------------------
        # Fabric-owned cspace target buffers per arm + cspace body part. The
        # palm path above already stages caller pose targets into owned buffers
        # (_native_palm_pose_targets) and points the feature at them; the cspace
        # path historically re-pointed the feature dict + damping_position
        # straight at the caller-supplied targets[cspace_key]. The captured
        # Attractor reads that tensor BY REFERENCE (attractor.py: x - features,
        # x - damping_position), so a caller that hands in a freshly-allocated
        # cspace target each step (instead of refilling one in place) leaves the
        # graph reading a stale/freed address on replay -> garbage/NaN at scale.
        # set_features now copies the caller target into these owned buffers and
        # points the feature + damping_position at them. Behavior-preserving for
        # in-place callers; robust to fresh-tensor callers.
        self._native_cspace_targets = {}
        for bp in self._arm_parts + self._cspace_parts:
            name = bp['name']
            self._native_cspace_targets[name] = torch.zeros(
                batch_size, len(bp['joint_indices']), device=device)
        # Owned buffers for the collision-input joint state (read by the
        # body_points taskmap FK inside the captured eval).
        self._cspace_position_in = torch.zeros_like(self.default_config)
        self._cspace_velocity_in = torch.zeros_like(self.default_config)
        # Lazily-allocated persistent buffers for the optional per-step scalars
        # (cspace_damping_gain / energy_target), so a runtime update is an
        # in-place write that the captured eval reads from a fixed address
        # rather than a re-pointed dict entry the graph would not pick up.
        self._cspace_damping_gain_buf = None
        self._energy_target_buf = None

    def add_joint_limit_repulsion(self):
        """Adds forcing joint repulsion to the fabric.

        Limits are collected ONLY for the independent (public) joint set.
        For URDFs with <mimic> joints, the mimic joints' physical limits
        propagate through the master via the mimic relation; the JL
        barrier only applies to the master DOF in cspace.
        """
        upper_joint_limits = []
        lower_joint_limits = []

        # Mimic-aware exclusion set: joints that have <mimic> tags are NOT
        # independent and should not get their own JL slot.
        mimic_names = set((self._mimic_info or {}).get("mimics_raw", {}).keys())

        # Support both newton API (joints_meta) and legacy API (urdfpy_robot).
        # joints_meta on the newton path is already trimmed to independents.
        if hasattr(self, 'joints_meta') and self.joints_meta:
            for jm in self.joints_meta:
                upper_joint_limits.append(jm.upper_limit)
                lower_joint_limits.append(jm.lower_limit)
        elif hasattr(self, 'urdfpy_robot') and self.urdfpy_robot is not None:
            # Use depth-first traversal to match joint ordering from fabric construction
            from fabrics_sim.prod.import_urdf import KinematicTree
            dfs_joints = KinematicTree(self.urdfpy_robot).get_depth_first_joints()
            for joint in dfs_joints:
                if joint.joint_type not in ('revolute', 'continuous', 'prismatic'):
                    continue
                if joint.name in mimic_names:
                    continue
                upper_joint_limits.append(joint.limit.upper)
                lower_joint_limits.append(joint.limit.lower)
        else:
            raise RuntimeError(
                "Cannot determine joint limits: neither joints_meta (newton) "
                "nor urdfpy_robot (legacy) is available on the base class."
            )

        # The JL taskmaps always normalize: x is (limit - q) / (upper - lower)
        # so the output lives in [0, 1] and JL parameters carry "fraction of
        # range" semantics that scale consistently across joints with very
        # different ranges (5.8 rad revolute arm joints vs 0.04 m prismatic
        # finger joints). Callers wanting absolute units should multiply
        # `get_taskmap_position("upper_joint_limit") /  ("lower_joint_limit")`
        # output by `(upper_joint_limits() - lower_joint_limits())`.

        # Upper joint limiting
        taskmap_name = "upper_joint_limit"
        taskmap = UpperJointLimitMap(
            upper_joint_limits, lower_joint_limits, self.batch_size, self.device)
        self.add_taskmap(taskmap_name, taskmap, graph_capturable=self.graph_capturable)

        is_forcing = True
        fabric_name = "joint_limit_repulsion"
        fabric = JointLimitRepulsion(is_forcing, self.fabric_params['joint_limit_repulsion'],
                                     self.device, graph_capturable=self.graph_capturable)
        self.add_fabric(taskmap_name, fabric_name, fabric)

        # Lower joint limiting
        taskmap_name = "lower_joint_limit"
        taskmap = LowerJointLimitMap(
            lower_joint_limits, upper_joint_limits, self.batch_size, self.device)
        self.add_taskmap(taskmap_name, taskmap, graph_capturable=self.graph_capturable)

        is_forcing = True
        fabric_name = "joint_limit_repulsion"
        fabric = JointLimitRepulsion(is_forcing, self.fabric_params['joint_limit_repulsion'],
                                     self.device, graph_capturable=self.graph_capturable)
        self.add_fabric(taskmap_name, fabric_name, fabric)

        # Save joint limits for later retrieval
        self._upper_joint_limits = torch.tensor(upper_joint_limits, device=self.device)
        self._lower_joint_limits = torch.tensor(lower_joint_limits, device=self.device)

        # Save per-body-part hand joint limits for normalized hand angle conversion
        self._hand_joint_limits = {}
        for bp in self._body_parts:
            if bp['type'] == 'hand':
                indices = bp['joint_indices']
                self._hand_joint_limits[bp['name']] = {
                    'lower': torch.tensor(
                        [lower_joint_limits[i] for i in indices], device=self.device),
                    'upper': torch.tensor(
                        [upper_joint_limits[i] for i in indices], device=self.device),
                }

    def upper_joint_limits(self):
        return self._upper_joint_limits

    def lower_joint_limits(self):
        return self._lower_joint_limits

    def hand_lower_joint_limits(self, hand_name=None):
        """Returns lower joint limits for a hand body part.
        If hand_name is None and there's exactly one hand, returns that one.
        """
        if hand_name is None:
            hand_names = list(self._hand_joint_limits.keys())
            if len(hand_names) == 1:
                hand_name = hand_names[0]
            else:
                raise ValueError(
                    f"Multiple hands found: {hand_names}. Specify hand_name.")
        return self._hand_joint_limits[hand_name]['lower']

    def hand_upper_joint_limits(self, hand_name=None):
        """Returns upper joint limits for a hand body part.
        If hand_name is None and there's exactly one hand, returns that one.
        """
        if hand_name is None:
            hand_names = list(self._hand_joint_limits.keys())
            if len(hand_names) == 1:
                hand_name = hand_names[0]
            else:
                raise ValueError(
                    f"Multiple hands found: {hand_names}. Specify hand_name.")
        return self._hand_joint_limits[hand_name]['upper']

    def add_geom_cspace_attractor(self, body_part):
        """Add a geometric cspace attractor for a body part using SliceMap."""
        name = body_part['name']
        indices = body_part['joint_indices']
        param_key = body_part['geom_cspace_attractor_param_key']

        taskmap_name = name + "_geom_cspace"
        taskmap = SliceMap(indices, self.device)
        self.add_taskmap(taskmap_name, taskmap, graph_capturable=self.graph_capturable)

        is_forcing = False
        fabric_name = "geom_cspace_attractor"
        fabric = Attractor(is_forcing, self.fabric_params[param_key],
                           self.device, graph_capturable=self.graph_capturable)
        self.add_fabric(taskmap_name, fabric_name, fabric)

    def add_body_part_cspace_attractor(self, body_part):
        """Adds a forcing cspace attractor for a body part using SliceMap."""
        name = body_part['name']
        indices = body_part['joint_indices']
        param_key = body_part['cspace_attractor_param_key']

        taskmap_name = name + "_cspace"
        taskmap = SliceMap(indices, self.device)
        self.add_taskmap(taskmap_name, taskmap, graph_capturable=self.graph_capturable)

        is_forcing = True
        fabric_name = "attractor"
        fabric = Attractor(is_forcing, self.fabric_params[param_key],
                           self.device, graph_capturable=self.graph_capturable)
        self.add_fabric(taskmap_name, fabric_name, fabric)

    def add_palm_points_attractor(self, arm_part):
        """Creates a 7-point pose taskmap on the palm and a forcing attractor.

        The arm body part MUST declare ``pose_target_frame`` (URDF link name)
        — the frame in which palm pose targets are expressed. For fixed-base
        robots this is conventionally the URDF root (e.g. ``panda_link0``);
        for mobile-base robots it's the link rigidly attached to the chassis
        (e.g. ``omni_chassis_base_link``).
        """
        name = arm_part['name']
        frames = arm_part['palm_control_point_frames']
        param_key = arm_part['palm_attractor_param_key']

        pose_target_frame = arm_part.get('pose_target_frame')
        assert pose_target_frame, (
            f"arm body part '{name}' must declare a non-empty "
            f"'pose_target_frame' (URDF link name) — this is the frame in "
            f"which palm pose targets are expressed. Example values: "
            f"'panda_link0' for a fixed-base arm, 'omni_chassis_base_link' "
            f"for a mobile-base arm. Got: {pose_target_frame!r}")

        taskmap_name = name + "_palm"
        taskmap = RobotFrameOriginsTaskMap(self.urdf_path, frames,
                                           self.batch_size, self.device,
                                           fabric_cspace_names=self.joint_names,
                                           mimic_info=self._mimic_info,
                                           reference_frame_name=pose_target_frame,
                                           usd_variants=self._kinematics_usd_variants)
        self.add_taskmap(taskmap_name, taskmap, graph_capturable=self.graph_capturable)

        fabric_name = "attractor"
        is_forcing = True
        fabric = Attractor(is_forcing, self.fabric_params[param_key],
                           self.device, graph_capturable=self.graph_capturable)
        self.add_fabric(taskmap_name, fabric_name, fabric)

    def _ensure_children_map(self):
        """Build and cache the URDF children/parent/joint_type maps."""
        if hasattr(self, '_children_map') and self._children_map:
            return self._children_map, self._parent_map
        if hasattr(self, 'urdfpy_robot') and self.urdfpy_robot is not None:
            self._children_map, self._parent_map, self._joint_type_map = \
                build_children_map_from_joints(self.urdfpy_robot.joints)
        else:
            self._children_map, self._parent_map, self._joint_type_map = \
                build_children_map_from_urdf(self.urdf_path)
        return self._children_map, self._parent_map

    def _ensure_link_to_bp(self):
        """Build and cache the link -> body part mapping."""
        if hasattr(self, '_link_to_bp') and self._link_to_bp:
            return self._link_to_bp
        children_map, _ = self._ensure_children_map()
        self._link_to_bp = build_link_to_body_part(
            self._body_parts, children_map, self._link_to_cspace_index)
        return self._link_to_bp

    def _resolve_collision_rules(self, collision_sphere_frames):
        """Resolve collision_rules into explicit sphere pairs."""
        rules = self.fabric_params['body_repulsion']['collision_rules']
        children_map, parent_map = self._ensure_children_map()
        link_to_bp = self._ensure_link_to_bp()
        joint_type_map = getattr(self, '_joint_type_map', None)
        return resolve_collision_rules(
            rules, collision_sphere_frames, self._body_parts,
            link_to_bp, children_map, parent_map, joint_type_map)

    def add_body_repulsion(self):
        """Creates body spheres and repulsion for self-collision and environment collision."""
        collision_sphere_frames = self.fabric_params['body_repulsion']['collision_sphere_frames']
        self.collision_sphere_radii = self.fabric_params['body_repulsion']['collision_sphere_radii']

        assert len(collision_sphere_frames) == len(self.collision_sphere_radii), \
            "length of link names does not equal length of radii"


        unknown = set(self._collision_avoidance) - set(self.get_body_part_names())
        if unknown:
            raise ValueError(
                f"collision_avoidance has unknown body parts: {sorted(unknown)}; "
                f"available: {self.get_body_part_names()}"
            )
        # Resolve ownership against the complete authored geometry before selecting
        # spheres. USD remains the source of their positions, radii and ordering.
        self._build_body_part_sphere_mapping(collision_sphere_frames)
        disabled = set()
        for name, enabled in self._collision_avoidance.items():
            if not enabled:
                disabled.update(self.get_sphere_indices_for_body_part(name))
        retained = [i for i in range(len(collision_sphere_frames)) if i not in disabled]
        collision_sphere_frames = [collision_sphere_frames[i] for i in retained]
        self.collision_sphere_radii = [self.collision_sphere_radii[i] for i in retained]
        self._collision_sphere_frames = collision_sphere_frames
        if disabled:
            self._build_body_part_sphere_mapping(collision_sphere_frames)
        if not collision_sphere_frames:
            self.base_fabric_repulsion = None
            self._empty_collision_positions = torch.empty(self.batch_size, 0, device=self.device)
            self._empty_collision_distances = torch.empty(self.batch_size, 0, device=self.device)
            self._empty_collision_status = torch.zeros(
                self.batch_size, dtype=torch.bool, device=self.device
            )
            return

        collision_sphere_pairs = self.fabric_params['body_repulsion'].get(
            'collision_sphere_pairs', [])

        # Calculate the body collision matrix
        collision_matrix = torch.zeros(
            len(collision_sphere_frames), len(collision_sphere_frames),
            dtype=int, device=self.device)

        if len(collision_sphere_pairs) == 0:
            # Try new collision_rules format first
            if 'collision_rules' in self.fabric_params['body_repulsion']:
                collision_sphere_pairs = self._resolve_collision_rules(
                    collision_sphere_frames)
            # Fall back to legacy collision_link_prefix_pairs
            elif 'collision_link_prefix_pairs' in self.fabric_params['body_repulsion']:
                collision_link_prefix_pairs = self.fabric_params['body_repulsion']['collision_link_prefix_pairs']
                for prefix1, prefix2 in collision_link_prefix_pairs:
                    frames_for_prefix1 = [s for s in collision_sphere_frames if prefix1 in s]
                    frames_for_prefix2 = [s for s in collision_sphere_frames if prefix2 in s]
                    for sphere1 in frames_for_prefix1:
                        for sphere2 in frames_for_prefix2:
                            collision_sphere_pairs.append([sphere1, sphere2])

        if disabled:
            active_frames = set(collision_sphere_frames)
            collision_sphere_pairs = [
                (a, b) for a, b in collision_sphere_pairs
                if a in active_frames and b in active_frames
            ]
        print(f"Collision sphere pairs: {len(collision_sphere_pairs)}")

        for sphere1, sphere2 in collision_sphere_pairs:
            collision_matrix[
                collision_sphere_frames.index(sphere1),
                collision_sphere_frames.index(sphere2)] = 1

        # Create taskmap
        taskmap_name = "body_points"
        taskmap = RobotFrameOriginsTaskMap(self.urdf_path, collision_sphere_frames,
                                           self.batch_size, self.device,
                                           fabric_cspace_names=self.joint_names,
                                           mimic_info=self._mimic_info,
                                           usd_variants=self._kinematics_usd_variants)
        self.add_taskmap(taskmap_name, taskmap, graph_capturable=self.graph_capturable)

        sphere_radius = torch.tensor(self.collision_sphere_radii, device=self.device)
        sphere_radius = sphere_radius.repeat(self.batch_size, 1)
        num_spheres = len(collision_sphere_frames)

        # Create base repulsion response calculator (runs the collision kernel)
        self.base_fabric_repulsion = BaseFabricRepulsion(
            self.fabric_params['body_repulsion'],
            self.batch_size,
            sphere_radius,
            collision_matrix,
            self.device)

        # Create root-space body sphere repulsion on identity taskmap.
        # Metric scaling is handled by the budget system in _normalize_and_scale_blocks.
        repulsion_params = dict(self.fabric_params['body_repulsion'])

        # Forcing repulsion
        fabric_forcing = RootSpaceBodySphereRepulsion(
            True, repulsion_params, self.batch_size, self.num_joints,
            num_spheres, self.collision_sphere_radii, self.device, self.graph_capturable)
        self.add_fabric("identity", "repulsion", fabric_forcing)

        # Geometric repulsion
        fabric_geom = RootSpaceBodySphereRepulsion(
            False, repulsion_params, self.batch_size, self.num_joints,
            num_spheres, self.collision_sphere_radii, self.device, self.graph_capturable)
        self.add_fabric("identity", "geom_repulsion", fabric_geom)

    def _build_body_part_sphere_mapping(self, collision_sphere_frames):
        """Maps collision sphere indices to body parts using root_frame boundaries.
        Each body part declares a root_frame. A link belongs to a body part if it
        is reachable from that body part's root frame by walking down the kinematic
        tree (through revolute and fixed joints) without crossing into another
        body part's root frame.
        """
        self._body_part_sphere_indices = {bp['name']: [] for bp in self._body_parts}

        link_to_bp = self._ensure_link_to_bp()

        # Validate root frames exist
        children_map, _ = self._ensure_children_map()
        all_links = set(children_map.keys())
        for children in children_map.values():
            all_links.update(children)
        for bp in self._body_parts:
            if 'root_frame' in bp:
                assert bp['root_frame'] in all_links, \
                    f"root_frame '{bp['root_frame']}' for body part '{bp['name']}' " \
                    f"not found in URDF."

        # Assign spheres to body parts
        for si, frame in enumerate(collision_sphere_frames):
            parent_link = get_parent_link_for_sphere(frame, link_to_bp)
            if parent_link is not None:
                bp_name = link_to_bp[parent_link]
                self._body_part_sphere_indices[bp_name].append(si)

        # Validation
        all_assigned = []
        for bp in self._body_parts:
            name = bp['name']
            indices = self._body_part_sphere_indices[name]

            # Each body part should have at least one sphere (warning, not fatal)
            if len(indices) == 0 and self._collision_avoidance.get(name, True):
                print(f"Warning: Body part '{name}' has no collision spheres.")

            all_assigned.extend(indices)

        # Full coverage: every sphere must be assigned
        unmapped = set(range(len(collision_sphere_frames))) - set(all_assigned)
        assert len(unmapped) == 0, \
            f"Unmapped collision spheres: {[collision_sphere_frames[i] for i in sorted(unmapped)]}"

        # No overlap: no sphere assigned to multiple body parts
        assert len(all_assigned) == len(set(all_assigned)), \
            "Collision sphere assigned to multiple body parts."

    def add_cspace_energy(self):
        """Add a Euclidean cspace energy on the NON-HAND joints, scaled by
        ``energies.cspace_scalar``. Hand joints are intentionally excluded
        from this energy so they're decoupled from the speed-control /
        energization budget — fingers are then driven only by the hand
        cspace attractor, JL barrier, and self-collision, without
        speed-control regulation interfering.

        Also ensures the ``identity`` taskmap exists, since
        ``add_body_repulsion`` and the external-forces / torque path
        depend on it.
        """
        # Ensure identity taskmap exists for body_repulsion + torque mode.
        if "identity" not in self.taskmap_containers:
            self.add_taskmap("identity", IdentityMap(self.device),
                             graph_capturable=self.graph_capturable)

        hand_joint_indices = set()
        for bp in self._body_parts:
            if bp.get('type') == 'hand':
                hand_joint_indices.update(bp['joint_indices'])
        non_hand_indices = [j for j in range(self.num_joints)
                             if j not in hand_joint_indices]
        if not non_hand_indices:
            return  # No non-hand joints (all-hand robot) -> skip energy.

        taskmap_name = "non_hand_cspace"
        self.add_taskmap(
            taskmap_name, SliceMap(non_hand_indices, self.device),
            graph_capturable=self.graph_capturable)
        cspace_scalar = self.fabric_params.get('energies', {}).get(
            'cspace_scalar', 1.0)
        self.add_energy(
            taskmap_name, "euclidean",
            EuclideanEnergy(self.batch_size, len(non_hand_indices),
                            self.device).scale(cspace_scalar))

    def add_palm_origin_energy(self):
        """Add a Euclidean energy on the palm origins of all arms, stacked
        into a single ``RobotFrameOriginsTaskMap``.

        Each arm contributes 3 dimensions (its palm origin xyz position).
        The palm-origin frame is conventionally the first entry of an
        arm's ``palm_control_point_frames`` list (e.g. ``r_palm_ctrl`` for
        kuka_allegro, ``l_palm_ctrl`` / ``r_palm_ctrl`` for a bimanual robot).

        Scaled by ``energies.palm_origin_scalar`` (default 1.0).
        """
        palm_origin_frames = []
        for bp in self._arm_parts:
            frames = bp.get('palm_control_point_frames', [])
            if not frames:
                continue
            palm_origin_frames.append(frames[0])
        if not palm_origin_frames:
            return  # No arms with palm frames -> skip.

        taskmap_name = "palm_origins"
        self.add_taskmap(
            taskmap_name,
            RobotFrameOriginsTaskMap(
                self.urdf_path, palm_origin_frames, self.batch_size,
                self.device, fabric_cspace_names=self.joint_names,
                mimic_info=self._mimic_info,
                usd_variants=self._kinematics_usd_variants),
            graph_capturable=self.graph_capturable)

        scalar = self.fabric_params.get('energies', {}).get(
            'palm_origin_scalar', 1.0)
        dim = 3 * len(palm_origin_frames)
        self.add_energy(
            taskmap_name, "palm_origin_energy",
            EuclideanEnergy(self.batch_size, dim, self.device).scale(scalar))

    def _build_constraint_taskmap(self, name, cfg):
        """Factory for a constraint taskmap from a YAML ``taskmap:`` sub-block."""
        t_type = cfg['type']
        if t_type == 'point_to_line':
            return PointToLineTaskMap(
                self.urdf_path,
                cfg['point_frame'],
                cfg['line_frame_a'],
                cfg['line_frame_b'],
                self.batch_size, self.device,
                fabric_cspace_names=self.joint_names,
                mimic_info=self._mimic_info,
                usd_variants=self._kinematics_usd_variants,
            )
        if t_type == 'frame_origins':
            # Positions of named frames in the fabric root frame; pairs with a
            # spring whose target can be updated per step via
            # set_constraint_target.
            return RobotFrameOriginsTaskMap(
                self.urdf_path,
                cfg['frames'],
                self.batch_size, self.device,
                fabric_cspace_names=self.joint_names,
                mimic_info=self._mimic_info,
                usd_variants=self._kinematics_usd_variants,
            )
        raise ValueError(
            f"Unknown constraint taskmap type '{t_type}' for constraint '{name}'. "
            f"Supported: 'point_to_line', 'frame_origins'.")

    def _build_constraint_attractor(self, name, cfg):
        """Factory for a constraint fabric term from a YAML ``attractor:`` sub-block."""
        a_type = cfg['type']
        if a_type == 'spring':
            params = {
                'mass': float(cfg['mass']),
                'stiffness': float(cfg['stiffness']),
                'damping': float(cfg['damping']),
            }
            return SpringAttractor(params, self.device,
                                   graph_capturable=self.graph_capturable)
        raise ValueError(
            f"Unknown constraint attractor type '{a_type}' for constraint '{name}'. "
            f"Supported: 'spring'.")

    def add_constraints(self):
        """Add optional user-declared constraints from the robot config YAML.

        A ``constraints:`` block may appear at the top level of the robot
        config. Each entry pairs a taskmap with a spring attractor and a target. Target buffers are allocated
        once at construction and routed into ``fabrics_features`` once; a target
        may later be rewritten in place with ``set_constraint_target``.

        YAML shape (per entry)::

            - name: <str>
              taskmap:
                type: point_to_line
                point_frame: <urdf link>
                line_frame_a: <urdf link>
                line_frame_b: <urdf link>
              attractor:
                type: spring
                mass: <float>
                stiffness: <float>
                damping: <float>
                target: [tx, ty, tz]     # dim must match taskmap output

        Absence of the key is a no-op; robots without constraints are unaffected.
        """
        constraints = self._robot_config.get('constraints') or []
        if not hasattr(self, '_constraint_targets'):
            self._constraint_targets = {}

        for c in constraints:
            name = c['name']
            taskmap_name = name + "_constraint"

            taskmap = self._build_constraint_taskmap(name, c['taskmap'])
            self.add_taskmap(taskmap_name, taskmap,
                             graph_capturable=self.graph_capturable)

            term = self._build_constraint_attractor(name, c['attractor'])
            fabric_name = c['attractor']['type'] + "_attractor"
            self.add_fabric(taskmap_name, fabric_name, term)

            target_list = c['attractor']['target']
            target_tensor = torch.tensor(target_list, device=self.device,
                                         dtype=torch.float32)
            target_batched = target_tensor.unsqueeze(0).expand(
                self.batch_size, -1).contiguous()
            self._constraint_targets[name] = target_batched
            # Route the owned target buffer into the fabrics_features plumbing
            # once; in-place updates (set_constraint_target) need no re-routing.
            if self.fabrics_features.get(taskmap_name) is None:
                self.fabrics_features[taskmap_name] = {}
            self.fabrics_features[taskmap_name][fabric_name] = target_batched

    def construct_fabric(self):
        """Construct the fabric by adding all components based on robot config."""
        # Common: joint limits
        self.add_joint_limit_repulsion()

        # Per-arm: geometric cspace attractor + palm pose attractor + forcing cspace attractor
        for bp in self._arm_parts:
            self.add_geom_cspace_attractor(bp)
            self.add_palm_points_attractor(bp)
            self.add_body_part_cspace_attractor(bp)

        # Per-cspace-part: geometric + forcing cspace attractor (hands, heads, legs, torsos, bases)
        for bp in self._cspace_parts:
            self.add_geom_cspace_attractor(bp)
            self.add_body_part_cspace_attractor(bp)

        # Common: cspace energy on non-hand joints (hand decoupled from
        # speed control on purpose).
        self.add_cspace_energy()

        # Common: palm-origin energy on the stacked arm palm origins.
        self.add_palm_origin_energy()

        # Common: body repulsion
        self.add_body_repulsion()

        # Optional: user-declared constraints (taskmap + attractor pairs)
        self.add_constraints()

    def convert_transform_to_points(self, palm_pose_target):
        """
        Converts a palm pose target (origin + flattened rotation) to 7 target points:
        origin, +/-x, +/-y, +/-z at 0.25m spacing.
        :param palm_pose_target: bx12 tensor (3 origin + 9 flattened rotation)
        :return: bx21 tensor (7 points x 3 coords)
        """
        palm_transform = torch.zeros(self.batch_size, 4, 4, device=self.device)
        palm_transform[:, 3, 3] = 1.
        palm_transform[:, :3, :3] = torch.transpose(
            palm_pose_target[:, 3:].reshape(self.batch_size, 3, 3), 1, 2)
        palm_transform[:, :3, 3] = palm_pose_target[:, :3]

        x_point = torch.zeros(self.batch_size, 4, device=self.device)
        x_neg_point = torch.zeros(self.batch_size, 4, device=self.device)
        x_point[:, 3] = 1.
        x_neg_point[:, 3] = 1.
        x_point[:, 0] = 0.25
        x_neg_point[:, 0] = -0.25

        y_point = torch.zeros(self.batch_size, 4, device=self.device)
        y_neg_point = torch.zeros(self.batch_size, 4, device=self.device)
        y_point[:, 3] = 1.
        y_neg_point[:, 3] = 1.
        y_point[:, 1] = 0.25
        y_neg_point[:, 1] = -0.25

        z_point = torch.zeros(self.batch_size, 4, device=self.device)
        z_neg_point = torch.zeros(self.batch_size, 4, device=self.device)
        z_point[:, 3] = 1.
        z_neg_point[:, 3] = 1.
        z_point[:, 2] = 0.25
        z_neg_point[:, 2] = -0.25

        palm_targets = torch.zeros(self.batch_size, 7 * 3, device=self.device)

        # Origin
        palm_targets[:, :3] = palm_pose_target[:, :3]
        # +/- x axis
        palm_targets[:, 3:6] = torch.bmm(palm_transform, x_point.unsqueeze(2)).squeeze(2)[:, :3]
        palm_targets[:, 6:9] = torch.bmm(palm_transform, x_neg_point.unsqueeze(2)).squeeze(2)[:, :3]
        # +/- y axis
        palm_targets[:, 9:12] = torch.bmm(palm_transform, y_point.unsqueeze(2)).squeeze(2)[:, :3]
        palm_targets[:, 12:15] = torch.bmm(palm_transform, y_neg_point.unsqueeze(2)).squeeze(2)[:, :3]
        # +/- z axis
        palm_targets[:, 15:18] = torch.bmm(palm_transform, z_point.unsqueeze(2)).squeeze(2)[:, :3]
        palm_targets[:, 18:21] = torch.bmm(palm_transform, z_neg_point.unsqueeze(2)).squeeze(2)[:, :3]

        return palm_targets

    def get_palm_pose(self, cspace_position, orientation_convention, arm_name=None):
        """
        Calculates the pose of the palm given joint angles and orientation convention.

        Returns the pose **expressed in the arm's declared ``pose_target_frame``**
        (see the per-arm YAML field). For a fixed-base arm whose ``pose_target_frame``
        is the URDF root, this is numerically identical to the world-frame pose.
        For a mobile-base arm it is the palm-in-chassis-frame pose
        — matching the convention of the pose target tensor consumed by
        ``set_features``. Use ``transform_pose_target_to_world_transform`` to
        compose this with the chassis world transform when a world-frame pose
        is needed (e.g. for visualization).

        :param cspace_position: bxN tensor, joint positions
        :param orientation_convention: str, "euler_zyx", "quaternion", or "transform"
        :param arm_name: str, name of the arm body part (optional if single arm)
        :return: palm pose tensor
        """
        if arm_name is None:
            if len(self._arm_parts) == 1:
                arm_name = self._arm_parts[0]['name']
            else:
                arm_names = [bp['name'] for bp in self._arm_parts]
                raise ValueError(
                    f"Multiple arms found: {arm_names}. Specify arm_name.")

        taskmap_name = arm_name + "_palm"
        palm_points, _ = self.get_taskmap(taskmap_name)(cspace_position, None)

        palm_origin = palm_points[:, :3]
        x_point = palm_points[:, 3:6]
        y_point = palm_points[:, 9:12]
        z_point = palm_points[:, 15:18]

        x_axis = torch.nn.functional.normalize(x_point - palm_origin, dim=1)
        y_axis = torch.nn.functional.normalize(y_point - palm_origin, dim=1)
        z_axis = torch.nn.functional.normalize(z_point - palm_origin, dim=1)

        rotation_matrix = torch.zeros(self.batch_size, 3, 3, device=self.device)
        rotation_matrix[:, :, 0] = x_axis
        rotation_matrix[:, :, 1] = y_axis
        rotation_matrix[:, :, 2] = z_axis

        if orientation_convention == "transform":
            palm_transform = torch.zeros(self.batch_size, 4, 4, device=self.device)
            palm_transform[:, 3, 3] = 1.
            palm_transform[:, :3, 3] = palm_origin
            palm_transform[:, :3, :3] = rotation_matrix
            return palm_transform

        if orientation_convention == "euler_zyx":
            orientation = matrix_to_euler(rotation_matrix)
        elif orientation_convention == "quaternion":
            orientation = matrix_to_quaternion(rotation_matrix)[:, [1, 2, 3, 0]]
        else:
            raise ValueError(
                'orientation_convention must be "euler_zyx", "quaternion", or "transform"')

        return torch.cat([palm_origin, orientation], dim=-1)

    def _resolve_arm_name(self, arm_name):
        if arm_name is None:
            if len(self._arm_parts) == 1:
                return self._arm_parts[0]['name']
            arm_names = [bp['name'] for bp in self._arm_parts]
            raise ValueError(
                f"Multiple arms found: {arm_names}. Specify arm_name.")
        return arm_name

    def get_pose_target_frame_world_transform(self, cspace_position,
                                              arm_name=None):
        """Return the world-frame transform ``(R_world, t_world)`` of the
        link declared as ``pose_target_frame`` for the given arm.
        ``R_world`` is ``(B, 3, 3)``, ``t_world`` is ``(B, 3)``. Useful
        for converting pose targets / palm-pose readings from the arm's
        declared reference frame into world frame (e.g. visualization)."""
        arm_name = self._resolve_arm_name(arm_name)
        taskmap_name = arm_name + "_palm"
        return self.get_taskmap(taskmap_name).get_reference_frame_world_transform(
            cspace_position)

    def transform_pose_target_to_world_transform(self, pose_target,
                                                 cspace_position,
                                                 arm_name=None):
        """Convert an (xyz + euler_zyx) palm pose target expressed in the
        arm's declared ``pose_target_frame`` into a (B, 4, 4) homogeneous
        transform in **world** frame. Compose with the live chassis FK so
        it tracks a moving base correctly.

        :param pose_target: (B, 6) — xyz + euler_zyx in the arm's
            ``pose_target_frame``.
        :param cspace_position: (B, num_joints) — current joints (drives FK
            on the reference link to produce the world transform).
        :param arm_name: optional str; required if multiple arms.
        :return: (B, 4, 4) world-frame homogeneous transform.
        """
        R_ref_w, t_ref_w = self.get_pose_target_frame_world_transform(
            cspace_position, arm_name)
        xyz_ref = pose_target[:, :3]
        R_pose_ref = euler_to_matrix(pose_target[:, 3:])  # (B, 3, 3)

        # Compose: R_world = R_ref_w @ R_pose_ref, t_world = t_ref_w + R_ref_w @ xyz_ref
        R_world = R_ref_w @ R_pose_ref
        t_world = t_ref_w + (R_ref_w @ xyz_ref.unsqueeze(-1)).squeeze(-1)

        out = torch.zeros(self.batch_size, 4, 4, device=self.device)
        out[:, 3, 3] = 1.0
        out[:, :3, :3] = R_world
        out[:, :3, 3] = t_world
        return out

    def sphere_index(self, frame_name):
        """Index of a collision-sphere frame, for addressing set_sphere_radius."""
        return self._collision_sphere_frames.index(frame_name)

    def sphere_radii_bn(self):
        """Live (batch, num_spheres) collision radii [m] the repulsion kernel reads, or None
        for a robot without collision spheres.

        A torch view, so it tracks set_sphere_radius. Change radii through set_sphere_radius:
        writing the view skips its validation and the repulsion budget refresh.
        """
        buffer = self._sphere_radius_buffer()
        return None if buffer is None else wp.torch.to_torch(buffer)

    def set_sphere_radius(self, index, radius):
        """Set one collision sphere's radius [m] while running, the same in every env.

        The radius must be finite and non-negative. Zero disables the sphere: it meets no mesh
        and no partner sphere, reports no collision and takes no share of the repulsion budget
        (RootSpaceBodySphereRepulsion.set_sphere_radii). get_sphere_radii and sphere_radii_bn
        both report the new value.

        Raises:
            ValueError: radius is not one finite, non-negative value. Nothing changes.
            IndexError: index addresses no collision sphere. Nothing changes.
        """
        radius = torch.as_tensor(radius, dtype=torch.float64)
        # The root-space terms weight their repulsion budget by one radius vector shared by
        # the batch, so per-env radii would silently use env 0's weights in every env.
        if radius.numel() != 1:
            raise ValueError("set_sphere_radius takes one radius for every env")
        radius_m = float(radius)
        if not math.isfinite(radius_m) or radius_m < 0.0:
            raise ValueError(f"sphere radius must be finite and non-negative, got {radius_m}")
        if not 0 <= index < len(self.collision_sphere_radii):
            raise IndexError(f"no collision sphere {index}")
        # The Warp buffer, not the source torch tensor: a subclass may rebuild
        # base_fabric_repulsion with its own copy. Writing that memory in place also survives
        # CUDA graph replay, which reuses the same allocation.
        radii_bn = self.sphere_radii_bn()
        # Resolved before the first write, so a fabric without these terms changes nothing.
        terms = [
            self.get_fabric_term("identity", name) for name in ("repulsion", "geom_repulsion")
        ]
        radii_bn[:, index] = radius_m
        self.collision_sphere_radii[index] = radius_m
        # Every sphere's budget share depends on this radius, see
        # RootSpaceBodySphereRepulsion.set_sphere_radii.
        for term in terms:
            term.set_sphere_radii(radii_bn[0])

    def _sphere_radius_buffer(self):
        """The Warp sphere_radius buffer of base_fabric_repulsion, or None without spheres."""
        if self.base_fabric_repulsion is None:
            return None
        return self.base_fabric_repulsion.allocated_data["sphere_radius"]

    def get_sphere_radii(self):
        """Returns the radii for the body collision spheres."""
        return self.collision_sphere_radii

    @property
    def collision_status(self):
        """Returns the collision state for each body sphere of the robot."""
        if self.num_collision_spheres == 0:
            return self._empty_collision_status
        return self.base_fabric_repulsion.collision_status

    def get_collision_debug_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return flattened sphere positions and distances, including empty opt-outs."""
        if self.num_collision_spheres == 0:
            return self._empty_collision_positions, self._empty_collision_distances
        positions = self.get_taskmap_position("body_points")
        distances = self.base_fabric_repulsion.signed_distance
        if positions is None or distances is None:
            raise RuntimeError("Collision debug state requested before Fabric evaluation")
        return positions, distances

    @property
    def num_collision_spheres(self):
        """Returns the total number of collision spheres."""
        return len(self._collision_sphere_frames)

    @property
    def collision_sphere_frames(self):
        """Returns the list of collision sphere frame names."""
        return self._collision_sphere_frames

    def get_sphere_indices_by_prefix(self, prefixes):
        """Returns indices of collision spheres whose frame names contain any of the prefixes.
        :param prefixes: str or list of str, frame name prefixes to match
        :return: list of int, sphere indices
        """
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        return [i for i, frame in enumerate(self._collision_sphere_frames)
                if any(prefix in frame for prefix in prefixes)]

    def get_sphere_indices_for_body_part(self, body_part_name):
        """Returns collision sphere indices associated with a body part.
        Derived from the body part's joint indices -> child links -> sphere frame matching.
        :param body_part_name: str, name of the body part
        :return: list of int, sphere indices
        """
        return self._body_part_sphere_indices[body_part_name]

    def create_sphere_repulsion_weights(self, device=None):
        """Creates a pre-allocated sphere repulsion weights tensor initialized to ones.
        Convenience for constructing the tensor to pass to set_features.
        :return: (batch_size, num_spheres) tensor of ones
        """
        if device is None:
            device = self.device
        return torch.ones(self.batch_size, self.num_collision_spheres, device=device)

    def compute_hand_angles_from_normalized(self, hand_angles_normalized,
                                            hand_name=None):
        """
        Converts normalized hand angles [-1, 1] to actual joint angles.
        :param hand_angles_normalized: bxK tensor of values in [-1, 1]
        :param hand_name: str, name of hand body part (optional if single hand)
        :return: bxK tensor of actual joint angles
        """
        lower = self.hand_lower_joint_limits(hand_name)
        upper = self.hand_upper_joint_limits(hand_name)
        hand_angles_normalized = 0.5 * hand_angles_normalized + 0.5
        return (upper - lower) * hand_angles_normalized + lower

    @property
    def body_parts(self):
        """Returns the list of body part config dicts."""
        return self._body_parts

    def get_body_part_names(self):
        """Returns a list of body part names."""
        return [bp['name'] for bp in self._body_parts]

    @property
    def arm_parts(self):
        """Returns the list of arm body part config dicts."""
        return self._arm_parts

    @property
    def cspace_parts(self):
        """Returns the list of non-arm (cspace-only) body part config dicts."""
        return self._cspace_parts

    def get_body_part(self, name):
        """Returns the body part config dict for the given name."""
        for bp in self._body_parts:
            if bp['name'] == name:
                return bp
        raise ValueError(f"No body part named '{name}'")


    def set_arm_cspace_control(self, arm_name: str) -> None:
        """Select joint-position targets for one arm after setting the action mode.

        The caller supplies this arm's ``<arm_name>_cspace`` target. Other arms
        keep their current mode, and existing CUDA graphs observe the toggle
        updates without recapture.
        """
        if arm_name not in {part['name'] for part in self._arm_parts}:
            raise ValueError(f"{arm_name!r} is not an arm body part")
        self._toggles[arm_name + "_pose"].zero_()
        self._toggles[arm_name + "_cspace"].fill_(1.0)

    def set_action_mode(self, action_mode):
        """
        Sets toggle tensors for the given action mode. Call this OUTSIDE the cuda
        graph before replaying. The toggles are pre-allocated tensors at fixed
        memory addresses, so writes here are visible to the graph on replay.

        :param action_mode: str, one of "cspace_pos", "torque",
                           "arm_pose_other_cspace_pos", or "arm_pose_other_torque"
        """
        if self.cspace_only and action_mode in ("arm_pose_other_cspace_pos", "arm_pose_other_torque"):
            raise ValueError("cspace_only fabric has no palm taskmaps; use cspace_pos")

        if action_mode == "cspace_pos":
            for bp in self._arm_parts:
                self._toggles[bp['name'] + "_pose"].zero_()
                self._toggles[bp['name'] + "_cspace"].fill_(1.)
                self._toggles[bp['name'] + "_geom_cspace"].fill_(0.1)
            for bp in self._cspace_parts:
                self._toggles[bp['name'] + "_cspace"].fill_(1.)
                self._toggles[bp['name'] + "_geom_cspace"].fill_(0.1)
            self._toggles["torque"].zero_()

        elif action_mode == "torque":
            for bp in self._arm_parts:
                self._toggles[bp['name'] + "_pose"].zero_()
                self._toggles[bp['name'] + "_cspace"].zero_()
                self._toggles[bp['name'] + "_geom_cspace"].fill_(1.)
            for bp in self._cspace_parts:
                self._toggles[bp['name'] + "_cspace"].zero_()
                self._toggles[bp['name'] + "_geom_cspace"].fill_(1.)
            self._toggles["torque"].fill_(1.)

        elif action_mode == "arm_pose_other_cspace_pos":
            # Arms: pose control. Hands/other cspace parts: cspace position control.
            for bp in self._arm_parts:
                self._toggles[bp['name'] + "_pose"].fill_(1.)
                self._toggles[bp['name'] + "_cspace"].zero_()
                self._toggles[bp['name'] + "_geom_cspace"].fill_(.1)
            for bp in self._cspace_parts:
                self._toggles[bp['name'] + "_cspace"].fill_(1.)
                self._toggles[bp['name'] + "_geom_cspace"].fill_(.1)
            self._toggles["torque"].zero_()

        elif action_mode == "arm_pose_other_torque":
            # Arms: pose control. Hands/other cspace parts: torque control.
            for bp in self._arm_parts:
                self._toggles[bp['name'] + "_pose"].fill_(1.)
                self._toggles[bp['name'] + "_cspace"].zero_()
                self._toggles[bp['name'] + "_geom_cspace"].fill_(.1)
            for bp in self._cspace_parts:
                self._toggles[bp['name'] + "_cspace"].zero_()
                self._toggles[bp['name'] + "_geom_cspace"].fill_(1.)
            self._toggles["torque"].fill_(1.)

        elif action_mode == "none":
            # Forcing attractors off, geometric cspace on for stability.
            # Only collision avoidance, joint limits, and geometric damping active.
            for bp in self._arm_parts:
                self._toggles[bp['name'] + "_pose"].zero_()
                self._toggles[bp['name'] + "_cspace"].zero_()
                self._toggles[bp['name'] + "_geom_cspace"].fill_(1.)
            for bp in self._cspace_parts:
                self._toggles[bp['name'] + "_cspace"].zero_()
                self._toggles[bp['name'] + "_geom_cspace"].fill_(1.)
            self._toggles["torque"].zero_()

        else:
            raise ValueError(
                f'action_mode must be "cspace_pos", "torque", '
                f'"arm_pose_other_cspace_pos", "arm_pose_other_torque", or "none", '
                f'got "{action_mode}"')

    def _stage_cspace_target(self, name, taskmap_name, value):
        """Copy `value` into the fabric-owned cspace target buffer for `name` and point BOTH the attractor feature and the term's
        damping_position at that same owned buffer (the caller tensor is never held by reference)."""
        buf = self._native_cspace_targets[name]
        buf.copy_(value)
        self.fabrics_features[taskmap_name]["attractor"] = buf
        self.get_fabric_term(taskmap_name, "attractor").damping_position = buf

    def set_features(self, targets, batched_cspace_position, batched_cspace_velocity,
                     object_ids, object_indicator, object_transforms,
                     object_velocities, cspace_damping_gain=None,
                     sphere_repulsion_weights=None, energy_target=None):
        """
        Passes input features to fabric terms. All code paths execute unconditionally
        so that this method is fully CUDA-graph capturable. Action mode switching is
        handled by toggle tensors set via set_action_mode() outside the graph.

        All four object-* arguments are REQUIRED. The canonical call is:

            ids, ind, tf, vel = world.get_object_ids()
            fabric.set_features(..., ids, ind, tf, vel)

        Passing ``None`` for ``object_transforms`` or ``object_velocities`` raises
        ``ValueError`` — the old identity fallback silently ignored YAML-declared
        object poses.

        :param targets: dict of targets keyed by body part name. Expected keys:
            For each arm body part (e.g. "right_arm"):
                "{name}_pose": bx6 tensor (xyz + euler_zyx)
                "{name}_cspace": bxK tensor (arm joint targets)
            For each non-arm body part (e.g. "right_hand", "head"):
                "{name}_cspace": bxK tensor (joint targets)
            Optional:
                "torque": bxN tensor (full joint-space torque)
        :param batched_cspace_position: bxN tensor, current joint positions
        :param batched_cspace_velocity: bxN tensor, current joint velocities
        :param object_ids: 2D int Warp array (from ``world.get_object_ids()[0]``)
        :param object_indicator: 2D Warp uint64 array (from ``world.get_object_ids()[1]``)
        :param object_transforms: warp array (B, max_obj, 7) — pass
            ``world.get_mesh_transforms()``.
        :param object_velocities: warp array (B, max_obj, 6) — pass
            ``world.get_mesh_velocities()``.
        :param cspace_damping_gain: bx1 tensor of positive scalars (optional)
        :param sphere_repulsion_weights: bxS tensor of per-sphere weights in [0,1] (optional).
            World avoidance only: 0=off, 1=full. Self-collision is unaffected.
            S is the retained sphere count after collision_avoidance selection.
        :param energy_target: scalar or bx1 tensor (optional). Overwrites
            ``fabric_params['speed_control']['energy_target']`` — the kinetic-energy
            ceiling used by the speed-control damping term. Only takes effect when
            ``fabric_params['speed_control']['active']`` is True in YAML.
        """
        if object_transforms is None or object_velocities is None:
            raise ValueError(
                "object_transforms and object_velocities are required. Call "
                "`ids, ind, tf, vel = world.get_object_ids()` and pass all four "
                "through to set_features so YAML-declared and bridge-driven poses "
                "are honored.")
        # Apply toggles to fabric params
        for bp in self._arm_parts:
            name = bp['name']
            param_key = bp['palm_attractor_param_key']
            self.fabric_params[param_key]['toggle'] = self._toggles[name + "_pose"]
            cspace_param_key = bp['cspace_attractor_param_key']
            self.fabric_params[cspace_param_key]['toggle'] = self._toggles[name + "_cspace"]
            geom_param_key = bp['geom_cspace_attractor_param_key']
            self.fabric_params[geom_param_key]['toggle'] = self._toggles[name + "_geom_cspace"]
        for bp in self._cspace_parts:
            name = bp['name']
            param_key = bp['cspace_attractor_param_key']
            self.fabric_params[param_key]['toggle'] = self._toggles[name + "_cspace"]
            geom_param_key = bp['geom_cspace_attractor_param_key']
            self.fabric_params[geom_param_key]['toggle'] = self._toggles[name + "_geom_cspace"]

        # Compose and apply torque, gated by torque toggle
        torque = targets.get("torque")
        if torque is not None:
            self.joint_torque.copy_(self._toggles["torque"] * torque)
        else:
            self.joint_torque.copy_(self._zero_torque)
        self.external_forces["identity"] = self.joint_torque

        # Set per-body-part geometric cspace attractor targets to default config
        for bp in self._body_parts:
            name = bp['name']
            geom_taskmap = name + "_geom_cspace"
            self.fabrics_features[geom_taskmap]["geom_cspace_attractor"] = \
                self._default_config_slices[name]

        # Cspace targets to stage: whatever the caller passes
        _staged_cspace = {bp['name']: targets[bp['name'] + "_cspace"] for bp in list(self._arm_parts) + list(self._cspace_parts)}

        # Process arm body parts: palm pose + arm cspace
        for bp in self._arm_parts:
            name = bp['name']

            # Palm pose target (always executed, toggle gates contribution)
            pose_key = name + "_pose"
            pose_target = targets[pose_key]
            self._palm_transform_targets[name][:, :3] = pose_target[:, :3]
            self._palm_transform_targets[name][:, 3:] = \
                torch.transpose(euler_to_matrix(
                    pose_target[:, 3:]), 1, 2).reshape(self.batch_size, 9)
            self._native_palm_pose_targets[name].copy_(
                self.convert_transform_to_points(self._palm_transform_targets[name]))

            palm_taskmap = name + "_palm"
            self.fabrics_features[palm_taskmap]["attractor"] = \
                self._native_palm_pose_targets[name]
            self.get_fabric_term(palm_taskmap, "attractor").damping_position = \
                self._native_palm_pose_targets[name]

            # Arm cspace target
            cspace_key = name + "_cspace"
            arm_cspace_taskmap = name + "_cspace"
            # Stage into the fabric-owned buffer (copy_) and point both the
            # feature and damping_position at it — never hold the caller tensor
            # by reference inside the captured graph.
            self._stage_cspace_target(name, arm_cspace_taskmap, _staged_cspace[name])

        # Process non-arm body parts: cspace targets
        for bp in self._cspace_parts:
            name = bp['name']
            self._stage_cspace_target(name, name + "_cspace", _staged_cspace[name])

        # Calculate body sphere positions/velocities for collision avoidance
        num_spheres = len(self.collision_sphere_radii)
        if num_spheres > 0:
            # Stage the collision-input joint state into owned buffers so the
            # body_points FK (captured) reads fixed addresses, not caller tensors.
            self._cspace_position_in.copy_(batched_cspace_position)
            self._cspace_velocity_in.copy_(batched_cspace_velocity)
            # Evaluate through the container so its cached _x/_jac stay populated
            # (body_points contributes no fabric term, so eval_natural skips it —
            # but get_taskmap_position("body_points") for sphere viz reads _x).
            bp_container = self.taskmap_containers["body_points"]
            body_point_pos, jac = bp_container.eval_taskmap(self._cspace_position_in)
            body_point_vel = torch.bmm(
                jac, self._cspace_velocity_in.unsqueeze(2)).squeeze(2)

            # Update per-sphere repulsion weights if provided (clamped to [0, 1])
            if sphere_repulsion_weights is not None:
                self.base_fabric_repulsion.sphere_weights.copy_(
                    sphere_repulsion_weights.clamp(0.0, 1.0))

            # Calculate signed distance and repulsion response
            self.base_fabric_repulsion.calculate_response(
                body_point_pos, body_point_vel, object_ids, object_indicator,
                object_transforms, object_velocities)

            # Pass collision response and Jacobian to root-space repulsion terms on identity
            repulsion_features = {
                'base_repulsion': self.base_fabric_repulsion,
                'jac': jac,
            }
            self.fabrics_features["identity"]["repulsion"] = repulsion_features
            self.fabrics_features["identity"]["geom_repulsion"] = repulsion_features

        # Set cspace damping gain if provided. Stage into a persistent buffer
        # (lazily sized on first warmup pass) so the captured eval reads the
        # value from a fixed address (fabric.py: force += gain * mass_velocity)
        # rather than from a dict re-pointed to a fresh per-step tensor.
        if cspace_damping_gain is not None:
            gain = cspace_damping_gain if torch.is_tensor(cspace_damping_gain) \
                else torch.as_tensor(float(cspace_damping_gain), device=self.device)
            if self._cspace_damping_gain_buf is None:
                self._cspace_damping_gain_buf = torch.zeros_like(gain)
                self.fabric_params['cspace_damping']['gain'] = self._cspace_damping_gain_buf
            self._cspace_damping_gain_buf.copy_(gain)

        # Set speed-control energy target if provided. Same staging rationale —
        # consumed at fabric.py: (energy > energy_target) inside the captured eval.
        if energy_target is not None:
            et = energy_target if torch.is_tensor(energy_target) \
                else torch.as_tensor(float(energy_target), device=self.device)
            if self._energy_target_buf is None:
                self._energy_target_buf = torch.zeros_like(et)
                self.fabric_params['speed_control']['energy_target'] = self._energy_target_buf
            self._energy_target_buf.copy_(et)


    def set_constraint_target(self, name: str, target: torch.Tensor) -> None:
        """Update a declared constraint's attractor target in place.

        The target tensor is shared with the fabrics_features plumbing, so the
        new value takes effect on the next eval without re-routing. The owned
        buffer keeps its storage, so the update is a plain device copy that may
        be recorded inside a CUDA graph (replays then consume whatever the
        caller's input tensor holds at replay time).

        Validation contract: the name, shape, dtype and device checks are
        host-side metadata checks and always apply. The finite-value check
        requires a device→host readback, so it is performed eagerly (and
        rejects before writing) except while the current CUDA stream is being
        captured, where a readback is illegal: a captured update copies the
        values unchecked and the caller is responsible for feeding finite
        inputs to the replays.
        """
        if name not in self._constraint_targets:
            raise KeyError(
                f"No constraint named '{name}'. Declared: "
                f"{sorted(self._constraint_targets)}")
        buf = self._constraint_targets[name]
        if not torch.is_tensor(target) or tuple(target.shape) != tuple(buf.shape):
            raise ValueError(f"constraint '{name}' target must be a tensor of shape {tuple(buf.shape)}")
        if target.dtype != buf.dtype or target.device != buf.device:
            raise ValueError(f"constraint '{name}' target dtype/device {target.dtype}/{target.device} != {buf.dtype}/{buf.device}")
        capturing = target.is_cuda and torch.cuda.is_current_stream_capturing()
        if not capturing and not bool(torch.isfinite(target).all()):
            raise ValueError(f"constraint '{name}' target must be finite")
        buf.copy_(target)


    def set_geom_cspace_rest_config(self, config: torch.Tensor) -> None:
        """Retarget the geometric cspace attractor's rest posture.

        The geometric (non-forcing) cspace attractor applies a weak null-space
        bias in every action mode, pulling each body part's redundancy toward a
        rest posture that ``set_features`` binds to ``default_config`` by
        default. This copies a new full-config posture into the graph-owned
        per-part rest buffers in place — preserving their tensor addresses — so
        it is safe to call before CUDA-graph capture and the captured eval reads
        the updated values on replay. Retargeting only the arm slices, for
        example, biases an arm's redundancy toward a hanging posture while its
        palm tracks a pose target.

        Args:
            config: (batch, num_joints) rest posture in fabric joint order.
        """
        if config.shape != self.default_config.shape:
            raise ValueError(
                f"set_geom_cspace_rest_config: expected shape "
                f"{tuple(self.default_config.shape)}, got {tuple(config.shape)}")
        for bp in self._body_parts:
            name = bp['name']
            self._default_config_slices[name].copy_(config.index_select(1, self._body_part_indices[name]))
