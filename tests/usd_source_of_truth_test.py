import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch
import warp as wp
import yaml
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.prod.kinematics import Kinematics
from fabrics_sim.utils.path_utils import get_robot_urdf_path, get_robot_usd_path
from fabrics_sim.utils.robot_trees import robot_tree_root
from fabrics_sim.utils.usd_collision_spheres import read_collision_spheres
from fabrics_sim.utils.utils import initialize_warp

ROBOTS = ("franka", "rizon4s_sharpa", "droid", "droid_fr3", "kuka_allegro")
ROOT = Path(__file__).resolve().parents[1]
VALID_KINEMATICS_SOURCES = {"urdf", "usd"}


def _robot_config(robot_name):
    with open(
        ROOT / "src" / "fabrics_sim" / "robot_configs" / f"{robot_name}.yaml", encoding="utf-8"
    ) as f:
        return yaml.safe_load(f)["robot"]


def _fabric_params(config):
    # The merge GlobalFabric applies: a robot may layer a short override on a base file.
    params = GlobalFabric.load_merged_params(
        config["fabric_params_filename"], config.get("fabric_params_base_filename")
    )
    spheres = read_collision_spheres(_open_test_stage(_usd_path(config)))
    params["body_repulsion"]["collision_sphere_frames"] = list(spheres)
    params["body_repulsion"]["collision_sphere_radii"] = list(spheres.values())
    return params


def _usd_path(config):
    return get_robot_usd_path(config["asset_tree"], config["robot_dir_name"], config["robot_name"])


def _required_task_frames(config, params):
    frames = set(params["body_repulsion"]["collision_sphere_frames"])
    for body_part in config["body_parts"]:
        for key in ("root_frame", "pose_target_frame"):
            if body_part.get(key):
                frames.add(body_part[key])
        frames.update(body_part.get("palm_control_point_frames", []))
        frames.update(body_part.get("fingertip_frames", []))

    for constraint in config.get("constraints", []):
        taskmap = constraint.get("taskmap", {})
        for key in ("point_frame", "line_frame_a", "line_frame_b"):
            if taskmap.get(key):
                frames.add(taskmap[key])
    return frames


def _configured_joint_order(config):
    joint_names = []
    for body_part in config["body_parts"]:
        joint_names.extend(body_part.get("joint_names", []))
    return joint_names


def _q_for_joint_order(q_by_name, joint_order):
    return torch.stack([q_by_name[name] for name in joint_order], dim=0).reshape(1, -1)


def _batched_default_q(config, batch_size=1):
    if "default_config_rad" in config:
        q = torch.tensor(config["default_config_rad"], dtype=torch.float32, device="cuda:0")
    else:
        q = torch.deg2rad(
            torch.tensor(config["default_config_deg"], dtype=torch.float32, device="cuda:0")
        )
    return q.repeat(batch_size, 1)


def _deterministic_qd(num_joints, batch_size=1):
    qd = torch.linspace(-0.25, 0.25, num_joints, dtype=torch.float32, device="cuda:0")
    return qd.repeat(batch_size, 1)


def _identity_child_joint_transforms(num_links, device):
    return wp.array(
        [wp.transform_identity() for _ in range(num_links)], dtype=wp.transform, device=device
    )


def test_importing_fabrics_leaves_newton_and_pxr_for_isaac_startup():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import fabrics_sim.fabrics.global_fabric; "
            "assert 'newton' not in sys.modules; assert 'pxr' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_robot_configs_declare_kinematics_source():
    config_dir = ROOT / "src" / "fabrics_sim" / "robot_configs"
    for config_path in sorted(config_dir.glob("*.yaml")):
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)["robot"]
        assert config["kinematics_source"] in VALID_KINEMATICS_SOURCES


def test_usd_assets_have_unambiguous_articulation_roots() -> None:
    extensions = {".usd", ".usda", ".usdc"}
    for path in sorted(p for p in _usd_files("*") if p.suffix in extensions):
        stage = _open_test_stage(path)
        roots = [
            prim.GetPath().pathString
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        assert len(roots) <= 1, (path, roots)


@pytest.mark.parametrize("robot_name", ROBOTS)
def test_usd_source_collision_sphere_frames_are_queryable(robot_name: str) -> None:
    config = _robot_config(robot_name)
    params = _fabric_params(config)
    expected = params["body_repulsion"]["collision_sphere_frames"]
    source_stage = _open_test_stage(_usd_path(config))
    prim_by_name = {}
    for prim in source_stage.Traverse():
        prim_by_name.setdefault(prim.GetName(), []).append(prim)

    # A collision frame must resolve to a body or one synthesized offset frame.
    for name in expected:
        matches = [
            p
            for p in prim_by_name.get(name, [])
            if (p.HasAPI(UsdPhysics.RigidBodyAPI) or p.GetAttribute("fabrics:offsetFrame"))
        ]
        assert len(matches) == 1, (name, matches)
        prim = matches[0]
        off = prim.GetAttribute("fabrics:offsetFrame")
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI) or (off and off.Get()), prim.GetPath()


def test_urdf_kinematics_outputs_match_pre_child_transform_behavior():
    """Adding joint_X_c to the kernels must not change legacy URDF output.

    URDF joints define the joint frame coincident with the child frame. The
    old kernels therefore behaved like every child-frame joint transform was
    identity. This test compares current outputs against that pre-change
    equivalent for FK, velocity, axes, and Jacobian outputs.
    """
    initialize_warp("0")
    config = _robot_config("franka")
    urdf_path = get_robot_urdf_path("franka", "franka", "franka")
    kin = Kinematics(urdf_path, batch_size=2, device="cuda:0")

    q = _batched_default_q(config, batch_size=2)
    q[1] = q[1] + 0.01 * torch.linspace(-1.0, 1.0, q.shape[1], dtype=torch.float32, device="cuda:0")
    qd = _deterministic_qd(q.shape[1], batch_size=2)
    q_wp = wp.torch.from_torch(q.contiguous())
    qd_wp = wp.torch.from_torch(qd.contiguous())

    outputs = {}
    for threaded in (False, True):
        kin.eval(q_wp, jacobians=True, thread_across_links=threaded)
        outputs[("fk", threaded)] = (
            kin.batch_link_transforms_torch.detach().clone(),
            kin.batch_joint_axes_torch.detach().clone(),
            kin.batch_link_jacobians_torch.detach().clone(),
        )
        kin.eval(q_wp, qd_wp, jacobians=True, thread_across_links=threaded)
        outputs[("velocity", threaded)] = (
            kin.batch_link_transforms_torch.detach().clone(),
            kin.batch_joint_axes_torch.detach().clone(),
            kin.batch_link_spatial_velocities_torch.detach().clone(),
            kin.batch_link_jacobians_torch.detach().clone(),
        )

    original_child_transforms = kin.joint_transforms_in_child_coords
    kin.joint_transforms_in_child_coords = _identity_child_joint_transforms(
        kin.num_links, kin.device
    )
    try:
        for threaded in (False, True):
            kin.eval(q_wp, jacobians=True, thread_across_links=threaded)
            fk_transforms, fk_axes, fk_jacobians = outputs[("fk", threaded)]
            assert torch.allclose(kin.batch_link_transforms_torch, fk_transforms, atol=1.0e-6)
            assert torch.allclose(kin.batch_joint_axes_torch, fk_axes, atol=1.0e-6)
            assert torch.allclose(kin.batch_link_jacobians_torch, fk_jacobians, atol=1.0e-6)

            kin.eval(q_wp, qd_wp, jacobians=True, thread_across_links=threaded)
            vel_transforms, vel_axes, vel_spatial, vel_jacobians = outputs[("velocity", threaded)]
            assert torch.allclose(kin.batch_link_transforms_torch, vel_transforms, atol=1.0e-6)
            assert torch.allclose(kin.batch_joint_axes_torch, vel_axes, atol=1.0e-6)
            assert torch.allclose(kin.batch_link_spatial_velocities_torch, vel_spatial, atol=1.0e-6)
            assert torch.allclose(kin.batch_link_jacobians_torch, vel_jacobians, atol=1.0e-6)
    finally:
        kin.joint_transforms_in_child_coords = original_child_transforms


@pytest.mark.parametrize("robot_name", ROBOTS)
def test_global_fabric_uses_usd_source_of_truth(robot_name):
    initialize_warp("0")
    config = _robot_config(robot_name)
    params = _fabric_params(config)

    assert config["kinematics_source"] == "usd"
    fabric = GlobalFabric(f"{robot_name}.yaml", 1, "cuda:0", 1.0 / 60.0, graph_capturable=False)

    assert fabric.urdf_path == _usd_path(config)
    assert fabric.get_joint_names() == _configured_joint_order(config)
    assert fabric.num_joints == _batched_default_q(config).shape[1]
    assert fabric.num_collision_spheres == len(params["body_repulsion"]["collision_sphere_frames"])


@pytest.mark.parametrize("robot_name", ROBOTS)
def test_usd_source_contains_all_configured_task_frames(robot_name):
    initialize_warp("0")
    config = _robot_config(robot_name)
    params = _fabric_params(config)
    kin = Kinematics(_usd_path(config), batch_size=1, device="cuda:0")

    missing = sorted(_required_task_frames(config, params) - set(kin.link_index_map))
    assert missing == []


# --- Structural invariants introduced by the URDFImporter 3.0 migration ------
#
# The base USD is now an instanceable package authored by the URDF importer
# toolchain (scripts/urdf_to_usd.py). These tests pin the structural
# contract the downstream toolchain (deltas, profiles, fabric parse, Isaac
# physics) depends on, so a bad base regen is caught here instead of at runtime.

BASE_USD_RELPATHS = (
    ("franka", "franka_sim/franka_sim.usd"),
    ("kuka_allegro", "kuka_allegro_sim/kuka_allegro_sim.usd"),
    ("rizon4s_sharpa", "rizon4s_sharpa/rizon4s_sharpa.usd"),
    ("droid", "droid_sim/droid_robotiq.usd"),
)
# Rizon's corrected display asset is a flat, fixed-base export. Its mass,
# geometry, and joint limits are checked against the source URDF below.
PACKAGED_BASE_USD_RELPATHS = tuple(
    (tree, path) for tree, path in BASE_USD_RELPATHS if tree != "rizon4s_sharpa"
)


def _usd_files(pattern: str) -> list[Path]:
    paths = []
    trees = {_robot_config(robot)["asset_tree"] for robot in ROBOTS}
    for tree in sorted(trees):
        directory = robot_tree_root(tree) / "USD"
        assert directory.is_dir(), directory
        paths.extend(directory.rglob(pattern))
    return paths


def _open_test_stage(path: str | Path) -> Usd.Stage:
    # Variant probes must not dirty layers shared with later parser tests.
    layer = Sdf.Layer.FindOrOpen(str(path))
    assert layer is not None, f"could not open {path}"
    session = Sdf.Layer.CreateAnonymous()
    stage = Usd.Stage.Open(layer, session)
    stage.SetEditTarget(session)
    return stage


def test_robot_usd_changelogs_cover_generated_delta_chain():
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_robot_changelogs import ROBOTS  # noqa: PLC0415

    for robot in ROBOTS:
        path = robot_tree_root(robot.asset_tree) / "USD" / robot.usd_dir / "CHANGELOG.md"
        assert path.exists(), f"missing {path}"
        text = path.read_text(encoding="utf-8")

        required = [
            robot.base_usd,
            "## Base USD",
            "## Base Corrections",
            "## Fabrics Deltas",
            "## Physics Delta",
            "## RL Delta",
            "## Profiles",
            "## Manual Change Entries",
        ]
        # A variant is a section of its parent's file with the variant's own layers.
        required.extend(f"## Variant: {variant.display_name}" for variant in robot.variants)
        for log in (robot, *robot.variants):
            required.append(log.base_usd)
            for layer_group in (
                log.correction_deltas,
                log.fabrics_deltas,
                (log.physics_delta,) if log.physics_delta else (),
                (log.rl_delta,) if log.rl_delta else (),
                log.profiles,
            ):
                required.extend(layer.name for layer in layer_group)

        missing = [item for item in required if item not in text]
        assert missing == [], f"{path} missing {missing}"


@pytest.mark.parametrize("tree,base_rel", PACKAGED_BASE_USD_RELPATHS)
def test_base_usd_variant_sets_present(tree: str, base_rel: str) -> None:
    stage = _open_test_stage(robot_tree_root(tree) / "USD" / base_rel)
    variants = stage.GetDefaultPrim().GetVariantSets()
    assert {"fixed", "floating"} <= set(variants.GetVariantSet("baseFixture").GetVariantNames())
    assert variants.GetVariantSet("Physics").GetVariantSelection() == "physx"


@pytest.mark.parametrize("tree,base_rel", PACKAGED_BASE_USD_RELPATHS)
def test_base_fixture_variants_have_single_articulation_root(tree: str, base_rel: str) -> None:
    stage = _open_test_stage(robot_tree_root(tree) / "USD" / base_rel)
    variants = stage.GetDefaultPrim().GetVariantSet("baseFixture")
    for selection in ("floating", "fixed"):
        variants.SetVariantSelection(selection)
        roots = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
        assert len(roots) == 1, (base_rel, selection, roots)
        root = roots[0]
        if selection == "fixed" and root.IsA(UsdPhysics.FixedJoint):
            assert root.GetName() == "base_fixture_world_joint"
            assert not _targets(root, "physics:body0")
            (body,) = _targets(root, "physics:body1")
            assert stage.GetPrimAtPath(body).HasAPI(UsdPhysics.RigidBodyAPI)
        else:
            assert root.HasAPI(UsdPhysics.RigidBodyAPI), (base_rel, selection, root)


@pytest.mark.parametrize("tree,base_rel", PACKAGED_BASE_USD_RELPATHS)
def test_base_usd_geometry_is_instanceable(tree: str, base_rel: str) -> None:
    stage = _open_test_stage(robot_tree_root(tree) / "USD" / base_rel)
    assert stage.GetPrototypes(), f"{base_rel}: geometry not instanceable"
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            assert not prim.IsInstance() and not prim.IsInstanceable(), prim.GetPath()


def test_profiles_compose_without_broken_references() -> None:
    from scripts.build_profiles import SINGLE_BASE

    base_paths = {}
    for robot, (directory, base) in SINGLE_BASE.items():
        usd_dir = robot_tree_root(_robot_config(robot)["asset_tree"]) / "USD" / directory
        base_paths[usd_dir] = usd_dir / base
    base_has_instances = {
        directory: bool(_open_test_stage(path).GetPrototypes())
        for directory, path in base_paths.items()
    }
    patterns = ("*_fabric.usd", "*_physics.usd", "*_full.usd", "*_rl.usd")
    profiles = sorted({path for pattern in patterns for path in _usd_files(pattern)})
    assert profiles, "No generated profiles found"
    for path in profiles:
        stage = _open_test_stage(path)
        assert any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in stage.Traverse()), path
        if base_has_instances[path.parent]:
            assert stage.GetPrototypes(), f"{path}: lost geometry instancing"


def test_fabric_and_rl_profiles_inherit_physics_delta() -> None:
    for suffix, delta in (("fabric", "fabrics"), ("rl", "rl")):
        profiles = sorted(_usd_files(f"*_{suffix}.usd"))
        assert profiles
        for path in profiles:
            stage = _open_test_stage(path)
            layers = list(stage.GetRootLayer().subLayerPaths)
            prefix = path.stem.removesuffix(f"_{suffix}")
            assert layers[0] == f"{prefix}_{delta}_delta.usda", path
            assert f"{prefix}_physics_delta.usda" in layers[1:], path


def _targets(prim: Usd.Prim, name: str) -> list[Sdf.Path]:
    relationship = prim.GetRelationship(name)
    return relationship.GetTargets() if relationship else []


def _joint_enabled(prim: Usd.Prim) -> bool:
    return UsdPhysics.Joint(prim).GetJointEnabledAttr().Get() is not False


def _connected_bodies(stage: Usd.Stage, start: Sdf.Path) -> set[Sdf.Path]:
    rigid = {prim.GetPath() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}

    def rigid_ancestor(path: Sdf.Path) -> Sdf.Path:
        # A joint may target an offset frame inside its owning rigid body.
        while path and path not in rigid:
            path = path.GetParentPath()
        return path

    adjacent = defaultdict(set)
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint) or not _joint_enabled(prim):
            continue
        for parent in _targets(prim, "physics:body0"):
            for child in _targets(prim, "physics:body1"):
                parent_body, child_body = rigid_ancestor(parent), rigid_ancestor(child)
                if parent_body and child_body:
                    adjacent[parent_body].add(child_body)
                    adjacent[child_body].add(parent_body)
    reached = {start}
    pending = [start]
    while pending:
        for neighbor in adjacent[pending.pop()]:
            if neighbor not in reached:
                reached.add(neighbor)
                pending.append(neighbor)
    return reached


def _assert_connected_articulation(stage: Usd.Stage) -> None:
    roots = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1, [prim.GetPath() for prim in roots]
    root = roots[0]
    start = root.GetPath()
    if root.IsA(UsdPhysics.FixedJoint):
        (start,) = _targets(root, "physics:body1")
        assert stage.GetPrimAtPath(start).HasAPI(UsdPhysics.RigidBodyAPI)
    rigid = {prim.GetPath() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    missing = rigid - _connected_bodies(stage, start)
    assert not missing, f"{stage.GetRootLayer().identifier}: disconnected rigid bodies {missing}"


def test_physics_profiles_have_no_disconnected_rigid_bodies() -> None:
    profiles = sorted(_usd_files("*_physics.usd"))
    assert profiles, "No generated physics profiles found"
    for path in profiles:
        stage = _open_test_stage(path)
        variants = stage.GetDefaultPrim().GetVariantSet("baseFixture")
        selections = [name for name in ("floating", "fixed") if name in variants.GetVariantNames()]
        for selection in selections or [None]:
            if selection is not None:
                variants.SetVariantSelection(selection)
            _assert_connected_articulation(stage)

    probe = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(probe, "/robot").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    orphan = UsdGeom.Xform.Define(probe, "/orphan").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(orphan)
    with pytest.raises(AssertionError, match="disconnected rigid bodies"):
        _assert_connected_articulation(probe)


def test_usd_joint_body_targets_compose_to_existing_prims() -> None:
    paths = {robot_tree_root(tree) / "USD" / rel for tree, rel in BASE_USD_RELPATHS}
    for pattern in ("*_fabric.usd", "*_physics.usd", "*_full.usd", "*_rl.usd"):
        paths.update(_usd_files(pattern))
    for path in sorted(paths):
        stage = _open_test_stage(path)
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint) or not _joint_enabled(prim):
                continue
            for name in ("physics:body0", "physics:body1"):
                for target in _targets(prim, name):
                    assert stage.GetPrimAtPath(target), (path, prim.GetPath(), name, target)


def _fixed_pin(stage: Usd.Stage) -> Sdf.Path:
    pins = [
        prim
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.Joint)
        and _joint_enabled(prim)
        and not _targets(prim, "physics:body0")
        and _targets(prim, "physics:body1")
    ]
    assert len(pins) == 1, f"expected one enabled world pin, got {pins}"
    assert pins[0].IsA(UsdPhysics.FixedJoint)
    (target,) = _targets(pins[0], "physics:body1")
    assert stage.GetPrimAtPath(target).HasAPI(UsdPhysics.RigidBodyAPI)
    return target


def test_fixed_variant_world_joint_pins_the_articulation_root() -> None:
    for tree, rel in PACKAGED_BASE_USD_RELPATHS:
        stage = _open_test_stage(robot_tree_root(tree) / "USD" / rel)
        variants = stage.GetDefaultPrim().GetVariantSet("baseFixture")
        assert "fixed" in variants.GetVariantNames()
        variants.SetVariantSelection("fixed")
        _fixed_pin(stage)

    # A disabled pin exists in the layer but cannot hold the robot in place.
    probe = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(probe, "/body").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    pin = UsdPhysics.FixedJoint.Define(probe, "/pin")
    pin.CreateBody1Rel().SetTargets([body.GetPath()])
    pin.CreateJointEnabledAttr(False)
    with pytest.raises(AssertionError, match="enabled world pin"):
        _fixed_pin(probe)


def test_fixed_variant_pinned_link_is_connected_to_the_floating_variant_root() -> None:
    for tree, rel in PACKAGED_BASE_USD_RELPATHS:
        stage = _open_test_stage(robot_tree_root(tree) / "USD" / rel)
        variants = stage.GetDefaultPrim().GetVariantSet("baseFixture")
        assert {"fixed", "floating"} <= set(variants.GetVariantNames())
        variants.SetVariantSelection("floating")
        roots = [
            prim.GetPath()
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        (root,) = roots
        variants.SetVariantSelection("fixed")
        assert _fixed_pin(stage) in _connected_bodies(stage, root), rel


def test_flat_rizon_base_matches_source_urdf():
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/verify_usd_against_urdf.py"),
            "--usd",
            str(robot_tree_root("rizon4s_sharpa") / "USD/rizon4s_sharpa/rizon4s_sharpa.usd"),
            "--urdf",
            get_robot_urdf_path("rizon4s_sharpa", "rizon4s_sharpa", "rizon4s_sharpa_no_spheres"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout


def test_flat_rizon_task_frames_match_urdf():
    initialize_warp("0")
    config = _robot_config("rizon4s_sharpa")
    frames = sorted(_required_task_frames(config, _fabric_params(config)))
    urdf = Kinematics(
        get_robot_urdf_path("rizon4s_sharpa", "rizon4s_sharpa", "rizon4s_sharpa_spheres"),
        1,
        device="cuda:0",
    )
    usd = Kinematics(_usd_path(config), 1, device="cuda:0")
    q = _batched_default_q(config)
    for delta in (0.0, 0.02):
        q_by_name = dict(zip(_configured_joint_order(config), q[0] + delta, strict=True))
        transforms = []
        for kin in (urdf, usd):
            q_local = _q_for_joint_order(q_by_name, kin.urdf_info.cspace_names)
            kin.eval(wp.torch.from_torch(q_local.contiguous()), jacobians=False)
            indices = [kin.link_index_map[name] for name in frames]
            transforms.append(kin.batch_link_transforms_torch[:, indices].clone())
        expected, actual = transforms
        torch.testing.assert_close(actual[..., :3], expected[..., :3], atol=2e-5, rtol=2e-5)
        quat_dot = (actual[..., 3:] * expected[..., 3:]).sum(dim=-1).abs()
        torch.testing.assert_close(quat_dot, torch.ones_like(quat_dot), atol=2e-5, rtol=2e-5)
