"""The droid_fr3 assets carry the FR3 joint limits and link masses on the stock Droid's inertials,
and stay generated from the stock Droid."""

import math
import pathlib
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import warp as wp
import yaml
from pxr import Gf, Usd, UsdPhysics

from fabrics_sim.prod.import_usd import parse_usd_annotated
from fabrics_sim.utils.path_utils import get_robot_usd_path
from fabrics_sim.utils.robot_trees import robot_tree_root
from fabrics_sim.utils.warp_compat import ModelBuilder
from scripts import build_droid_fr3_plant_delta, build_droid_fr3_urdfs, build_robot_usds


def _robot_config() -> dict:
    """The droid_fr3 robot config, the source of the home pose and the joint names."""
    path = pathlib.Path(build_robot_usds.ROOT) / "src/fabrics_sim/robot_configs/droid_fr3.yaml"
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)["robot"]


# The Robotiq master joint's range, which droid_fr3 shares with the stock Droid.
GRIPPER_LIMITS_RAD = (0.0, 0.8)
NUM_ARM_LINKS = 8
# USD stores inertials as float32.
INERTIAL_ATOL = 1.0e-6


@pytest.mark.parametrize(
    ("script", "outputs"),
    [
        (
            "build_droid_fr3_urdfs.py",
            ("urdf/droid/droid_fr3_robotiq.urdf", "urdf/droid/droid_fr3_robotiq_no_spheres.urdf"),
        ),
        ("build_droid_appearance_delta.py", ("USD/droid_sim/droid_appearance_delta.usda",)),
        (
            "build_droid_fr3_plant_delta.py",
            (
                "USD/droid_sim/droid_fr3_plant_delta.usda",
                "USD/droid_sim/droid_fr3_spawn_delta.usda",
                "USD/droid_sim/droid_fr3_robotiq.usd",
            ),
        ),
    ],
)
def test_droid_generators_reproduce_assets_in_a_writable_copy(
    tmp_path: pathlib.Path, script: str, outputs: tuple[str, ...]
) -> None:
    source = robot_tree_root("droid")
    working = tmp_path / "models"
    shutil.copytree(source, working)
    # Cache generations are read-only; only the separate working copy becomes writable.
    working.chmod(0o755)
    for path in working.rglob("*"):
        if path.is_dir():
            path.chmod(0o755)
    expected = {name: (source / name).read_bytes() for name in outputs}
    for name in outputs:
        (working / name).unlink()
    subprocess.run(
        [sys.executable, str(build_robot_usds.SCRIPTS / script), "--models-dir", str(working)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert {name: (working / name).read_bytes() for name in outputs} == expected
    assert {name: (source / name).read_bytes() for name in outputs} == expected


@pytest.mark.parametrize(("stock_name", "fr3_name"), build_droid_fr3_urdfs.URDF_PAIRS)
def test_droid_fr3_urdf_is_the_generated_stock_urdf(stock_name: str, fr3_name: str) -> None:
    urdf_dir = robot_tree_root("droid") / "urdf" / "droid"
    stock_text = (urdf_dir / stock_name).read_text(encoding="utf-8")
    expected = build_droid_fr3_urdfs.fr3_urdf_text(stock_text)
    assert (urdf_dir / fr3_name).read_text(encoding="utf-8") == expected, (
        f"{fr3_name} is stale: run scripts/build_droid_fr3_urdfs.py"
    )


def test_droid_fr3_usd_carries_fr3_limits() -> None:
    info = parse_usd_annotated(
        get_robot_usd_path("droid", "droid_sim", "droid_fr3_fabric"),
        ModelBuilder(),
        wp.transform_identity(),
        include_collisions=False,
    )
    limits_by_joint = dict(zip(info.cspace_names, info.cspace_joint_limits, strict=True))
    expected_by_joint = {
        f"panda_joint{index}": limits
        for index, limits in enumerate(build_droid_fr3_urdfs.FR3_JOINT_LIMITS_RAD, start=1)
    }
    expected_by_joint["robotiq_finger_joint"] = GRIPPER_LIMITS_RAD
    # The parser also lists the five Robotiq mimic joints, which are not independent DOFs.
    for name, expected in expected_by_joint.items():
        assert limits_by_joint[name] == pytest.approx(expected, abs=1.0e-5), name


def _tensor(xx: float, xy: float, xz: float, yy: float, yz: float, zz: float) -> np.ndarray:
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _usd_arm_inertials(usd_name: str) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(mass, centre of mass, inertia tensor) of panda_link0..7, in the link frames."""
    stage = Usd.Stage.Open(get_robot_usd_path("droid", "droid_sim", usd_name))
    links = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.MassAPI)}
    inertials = []
    for index in range(NUM_ARM_LINKS):
        mass_api = UsdPhysics.MassAPI(links[f"panda_link{index}"])
        axes = mass_api.GetPrincipalAxesAttr().Get()
        rotation = Gf.Matrix3d().SetRotate(Gf.Quatd(axes.GetReal(), Gf.Vec3d(axes.GetImaginary())))
        # Gf matrices act on row vectors: the rows are the principal axes in link coordinates.
        principal_axes = np.array(rotation).T
        moments = np.diag(np.array(mass_api.GetDiagonalInertiaAttr().Get()))
        inertials.append(
            (
                mass_api.GetMassAttr().Get(),
                np.array(mass_api.GetCenterOfMassAttr().Get()),
                principal_axes @ moments @ principal_axes.T,
            )
        )
    return inertials


def _assert_inertials_match(actual: list, expected: list) -> None:
    for index, ((mass, com, tensor), (mass_ref, com_ref, tensor_ref)) in enumerate(
        zip(actual, expected, strict=True)
    ):
        assert mass == pytest.approx(mass_ref, rel=1.0e-6), index
        np.testing.assert_allclose(com, com_ref, atol=INERTIAL_ATOL, err_msg=str(index))
        np.testing.assert_allclose(tensor, tensor_ref, atol=INERTIAL_ATOL, err_msg=str(index))


def _stock_droid_inertials() -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(mass, centre of mass, inertia tensor) of panda_link0..7 as the stock Droid URDF states
    them."""
    urdf = ET.parse(robot_tree_root("droid") / "urdf/droid/droid_robotiq.urdf").getroot()
    expected = []
    for index in range(NUM_ARM_LINKS):
        inertial = urdf.find(f"link[@name='panda_link{index}']/inertial")
        origin = inertial.find("origin")
        assert [float(v) for v in origin.get("rpy", "0 0 0").split()] == [0.0, 0.0, 0.0]
        inertia = inertial.find("inertia").attrib
        expected.append(
            (
                float(inertial.find("mass").get("value")),
                np.array([float(v) for v in origin.get("xyz").split()]),
                _tensor(*(float(inertia[k]) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))),
            )
        )
    return expected


def test_principal_axes_convention_reproduces_the_stock_droid_import() -> None:
    """The URDF importer's principal axes for the stock Droid rebuild the URDF's inertia tensors
    the same way the droid_fr3 test below reads them."""
    _assert_inertials_match(_usd_arm_inertials("droid_robotiq"), _stock_droid_inertials())


def _droid_fr3_inertials() -> list[tuple[float, np.ndarray, np.ndarray]]:
    """The FR3 masses on the stock Droid's centres of mass and inertia tensors."""
    return [
        (mass, com, tensor)
        for mass, (_, com, tensor) in zip(
            build_droid_fr3_plant_delta.FR3_LINK_MASSES_KG, _stock_droid_inertials(), strict=True
        )
    ]


@pytest.mark.parametrize("usd_name", ["droid_fr3_spawn", "droid_fr3_physics"])
def test_droid_fr3_usd_carries_fr3_masses_on_the_stock_inertials(usd_name: str) -> None:
    _assert_inertials_match(_usd_arm_inertials(usd_name), _droid_fr3_inertials())


def _newton_arm_inertials(usd_name: str) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(mass, centre of mass, inertia tensor) of panda_link0..7 as Newton imports them."""
    builder = ModelBuilder()
    parse_usd_annotated(
        get_robot_usd_path("droid", "droid_sim", usd_name),
        builder,
        wp.transform_identity(),
        include_collisions=False,
    )
    # Newton labels bodies by prim path.
    body_ids = {str(label).rsplit("/", 1)[-1]: i for i, label in enumerate(builder.body_label)}
    inertials = []
    for index in range(NUM_ARM_LINKS):
        body_id = body_ids[f"panda_link{index}"]
        inertials.append(
            (
                float(builder.body_mass[body_id]),
                np.array(builder.body_com[body_id]),
                np.array(builder.body_inertia[body_id]).reshape(3, 3),
            )
        )
    return inertials


def test_newton_imports_the_fr3_masses_on_the_stock_inertials() -> None:
    """Newton reads the base's newton:inertia (the Panda tensor) and the delta's physics:mass. The
    fabric imports its kinematics this way."""
    _assert_inertials_match(_newton_arm_inertials("droid_fr3_fabric"), _droid_fr3_inertials())


def _articulation_roots(usd_name: str) -> list[str]:
    stage = Usd.Stage.Open(get_robot_usd_path("droid", "droid_sim", usd_name))
    return sorted(p.GetName() for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))


@pytest.mark.parametrize(
    "usd_name", ["droid_fr3_spawn", "droid_fr3_physics", "droid_fr3_rl", "droid_fr3_full"]
)
def test_droid_fr3_simulation_profiles_root_on_the_world_joint(usd_name: str) -> None:
    """Rooted on panda_link0 behind the world joint, PhysX lets the base float off on reset."""
    assert _articulation_roots(usd_name) == ["base_fixture_world_joint"]


def test_droid_fr3_fabric_profile_roots_on_the_base_link() -> None:
    """The fabric's USD parser needs the articulation root on a link."""
    assert _articulation_roots("droid_fr3_fabric") == ["panda_link0"]


def _newton_self_collision(usd_name: str) -> bool:
    """The resolved Newton self-collision opinion on the profile's articulation root."""
    stage = Usd.Stage.Open(get_robot_usd_path("droid", "droid_sim", usd_name))
    (root,) = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    attribute = root.GetAttribute("newton:selfCollisionEnabled")
    assert attribute and attribute.HasAuthoredValue(), f"{usd_name}: no Newton opinion on the root"
    return bool(attribute.Get())


@pytest.mark.parametrize(
    "usd_name",
    ["droid_fr3_spawn", "droid_fr3_physics", "droid_fr3_rl", "droid_fr3_full", "droid_fr3_fabric"],
)
def test_droid_fr3_profiles_keep_newton_self_collisions_off(usd_name: str) -> None:
    """The root's Newton opinion moves with the root: Newton reads self-collision from the
    articulation-root prim alone, so a root without one would turn it on. The stock Droid has it
    off, and so does every droid_fr3 profile."""
    assert _newton_self_collision(usd_name) is False
    assert _newton_self_collision("droid_physics") is False


def test_regeneration_writes_the_fr3_urdfs_before_their_readers() -> None:
    """A stock Droid URDF edit reaches droid_fr3 in one build_robot_usds.py run."""
    order = {script: position for position, script in enumerate(build_robot_usds.DELTA_CHAIN)}
    for reader in ("build_droid_fr3_plant_delta.py", "build_fabrics_delta.py"):
        assert order["build_droid_fr3_urdfs.py"] < order[reader], reader


def test_regeneration_writes_the_appearance_delta_before_its_readers() -> None:
    """A Droid base re-import reaches the appearance delta in one build_robot_usds.py run."""
    order = {script: position for position, script in enumerate(build_robot_usds.DELTA_CHAIN)}
    for reader in ("build_droid_fr3_plant_delta.py", "build_physics_delta.py", "build_profiles.py"):
        assert order["build_droid_appearance_delta.py"] < order[reader], reader


@pytest.mark.parametrize("usd_name", ["droid_fr3_rl", "droid_fr3_full"])
def test_rl_and_full_profiles_reset_the_arm_to_the_config_home_pose(usd_name: str) -> None:
    """The RL and full profiles reset to the pose the fabric anchors its cspace attractor to."""
    config = _robot_config()
    joint_names = [name for part in config["body_parts"] for name in part["joint_names"]]
    home = dict(zip(joint_names, config["default_config_rad"], strict=True))
    stage = Usd.Stage.Open(str(get_robot_usd_path("droid", "droid_sim", usd_name)))
    for name, value_rad in home.items():
        joint = next(p for p in stage.Traverse() if p.GetName() == name)
        expected_deg = pytest.approx(math.degrees(value_rad), abs=1e-4)
        for attribute in ("state:angular:physics:position", "drive:angular:physics:targetPosition"):
            assert joint.GetAttribute(attribute).Get() == expected_deg, (name, attribute)
