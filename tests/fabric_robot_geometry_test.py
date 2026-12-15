"""The geometry-free Fabric model is an explicit Newton caller choice."""

import gc
import inspect
import weakref
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip("newton")

from fabrics_sim.fabrics import fabric as fabric_module  # noqa: E402
from fabrics_sim.fabrics.fabric import BaseFabric  # noqa: E402
from fabrics_sim.fabrics.global_fabric import GlobalFabric  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device() -> Iterator[None]:
    with wp.ScopedDevice("cpu"):
        yield


def owner() -> BaseFabric:
    return BaseFabric(
        "cpu",
        2,
        1.0 / 120.0,
        "unused.yaml",
        fabric_params={"joint_limits": {"acceleration": [1.0, 1.0], "jerk": [2.0, 2.0]}},
    )


def authored_robot(path: Path) -> Path:
    links = []
    for index, name in enumerate(("root", "arm", "spacer", "slider", "follower"), start=2):
        links.append(f"""<link name="{name}">
          <inertial><origin xyz="0.1 -0.2 0.3" rpy="0.2 0.3 -0.1"/>
            <mass value="{index}"/>
            <inertia ixx="0.3" ixy="0.01" ixz="0.02" iyy="0.4" iyz="0.03" izz="0.5"/>
          </inertial>
          <collision><geometry><box size="0.2 0.3 0.4"/></geometry></collision>
          <visual><geometry><sphere radius="0.1"/></geometry></visual>
        </link>""")
    path.write_text(f"""<robot name="fabric_geometry">
      {"".join(links)}
      <joint name="hinge" type="revolute"><parent link="root"/><child link="arm"/>
        <axis xyz="0 1 0"/><limit lower="-0.7" upper="1.2" effort="10" velocity="2"/>
      </joint>
      <joint name="fixed" type="fixed"><parent link="arm"/><child link="spacer"/>
        <origin xyz="0 0 0.2"/>
      </joint>
      <joint name="slide" type="prismatic"><parent link="spacer"/><child link="slider"/>
        <axis xyz="1 0 0"/><limit lower="0.1" upper="0.8" effort="8" velocity="1"/>
      </joint>
      <joint name="mimic" type="revolute"><parent link="slider"/><child link="follower"/>
        <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="8" velocity="1"/>
        <mimic joint="hinge" multiplier="-0.5" offset="0.2"/>
      </joint>
    </robot>""")
    return path


@pytest.mark.parametrize("explicit", [False, True])
def test_default_preserves_raw_import_and_inferred_mass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    path = tmp_path / "inferred.urdf"
    path.write_text("""<robot name="inferred"><link name="root"/>
      <link name="arm"><collision><geometry><box size="1 2 3"/></geometry></collision></link>
      <joint name="hinge" type="revolute"><parent link="root"/><child link="arm"/>
        <axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="10" velocity="2"/>
      </joint></robot>""")
    monkeypatch.setattr(fabric_module, "get_robot_urdf_path", lambda *_: str(path))
    parse = Mock(wraps=fabric_module.parse_urdf)
    monkeypatch.setattr(fabric_module, "parse_urdf", parse)
    full = owner()
    kwargs = {"include_collisions": True} if explicit else {}
    full.load_robot("fixture", "fixture", 2, asset_tree="fixture", **kwargs)
    assert parse.call_count == 1 and parse.call_args.args[0] == str(path)
    assert parse.call_args.kwargs == {}
    assert full.model.shape_count == 1 and full.model.ground is True
    np.testing.assert_array_equal(full.model.body_mass.numpy(), [0.0, 6000.0])

    stripped = owner()
    stripped.load_robot("fixture", "fixture", 2, asset_tree="fixture", include_collisions=False)
    assert parse.call_count == 1
    assert stripped.model.shape_count == 0
    np.testing.assert_array_equal(stripped.model.body_mass.numpy(), [0.0, 0.0])


def test_geometry_free_preserves_authored_model_metadata_and_mimics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = authored_robot(tmp_path / "authored.urdf")
    monkeypatch.setattr(fabric_module, "get_robot_urdf_path", lambda *_: str(path))
    full, stripped = owner(), owner()
    full.load_robot("fixture", "fixture", 2, asset_tree="fixture")
    stripped.load_robot("fixture", "fixture", 2, asset_tree="fixture", include_collisions=False)
    assert full.model.shape_count == 10 and stripped.model.shape_count == 0
    assert full.model is not stripped.model
    assert stripped.model.device.is_cpu and stripped.model.ground is True
    assert full.get_joint_names() == stripped.get_joint_names() == ["hinge", "slide"]
    assert full.full_joint_names == stripped.full_joint_names == ["hinge", "slide", "mimic"]
    assert full.num_joints == stripped.num_joints == 2
    assert full.num_joints_full == stripped.num_joints_full == 3
    assert [asdict(value) for value in full.joints_meta] == [
        asdict(value) for value in stripped.joints_meta
    ]
    assert full._link_to_cspace_index == stripped._link_to_cspace_index
    q = torch.tensor([[0.2, 0.4], [-0.4, 0.7]])
    torch.testing.assert_close(full.expand_q(q), stripped.expand_q(q), rtol=0, atol=0)
    torch.testing.assert_close(
        stripped.expand_q(q), torch.tensor([[0.2, 0.4, 0.1], [-0.4, 0.7, 0.4]])
    )
    for name in (
        "body_mass",
        "body_inv_mass",
        "body_inertia",
        "body_inv_inertia",
        "body_com",
        "joint_q",
        "joint_qd",
        "joint_type",
        "joint_parent",
        "joint_child",
        "joint_X_p",
        "joint_X_c",
        "joint_axis",
        "joint_limit_lower",
        "joint_limit_upper",
    ):
        np.testing.assert_array_equal(
            getattr(full.model, name).numpy(), getattr(stripped.model, name).numpy()
        )
    assert full.root_metrics.shape == stripped.root_metrics.shape == (2, 2, 2)
    assert full.root_metrics.data_ptr() != stripped.root_metrics.data_ptr()
    refs = [weakref.ref(full), weakref.ref(full.model), weakref.ref(full.root_metrics)]
    del full
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert stripped.model.body_count == 5


def test_legacy_geometry_free_request_fails_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fabric_module, "HAS_NEWTON", False)
    resolve = Mock(side_effect=AssertionError("must reject before resolving a robot"))
    monkeypatch.setattr(fabric_module, "get_robot_urdf_path", resolve)
    with pytest.raises(ValueError, match="include_collisions=False.*Newton"):
        owner().load_robot("fixture", "fixture", 2, asset_tree="fixture", include_collisions=False)
    resolve.assert_not_called()


@pytest.mark.parametrize("choice", [None, True, False])
@pytest.mark.parametrize(
    "robot_config, source, tree",
    [("kuka_allegro.yaml", "usd", "kuka_allegro"), ("rizon4s_sharpa.yaml", "usd", "rizon4s_sharpa")],
)
def test_global_fabric_forwards_without_changing_default(
    monkeypatch: pytest.MonkeyPatch,
    choice: bool | None,
    robot_config: str,
    source: str,
    tree: str,
) -> None:
    class LoaderReached(Exception):
        pass

    load = Mock(side_effect=LoaderReached)
    monkeypatch.setattr(BaseFabric, "load_robot", load)
    kwargs = {} if choice is None else {"include_collisions": choice}
    with pytest.raises(LoaderReached):
        GlobalFabric(robot_config, 1, "cpu", 1.0 / 120.0, False, "ldu", **kwargs)
    assert load.call_args.kwargs == {
        "asset_tree": tree,
        "kinematics_source": source,
        "include_collisions": True if choice is None else choice,
    }


def test_geometry_selector_is_keyword_only_and_default_true() -> None:
    for method in (BaseFabric.load_robot, GlobalFabric.__init__):
        parameter = inspect.signature(method).parameters["include_collisions"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is True


@pytest.mark.parametrize("choice", [None, False])
def test_urdf_global_fabric_keeps_a_finalized_per_instance_model(choice: bool | None) -> None:
    from pxr import Usd

    from fabrics_sim.utils.path_utils import get_robot_usd_path
    from fabrics_sim.utils.usd_collision_spheres import read_collision_spheres

    spheres = read_collision_spheres(Usd.Stage.Open(
        get_robot_usd_path("kuka_allegro", "kuka_allegro_sim", "kuka_allegro_fabric")))
    kwargs = {} if choice is None else {"include_collisions": choice}
    fabric = GlobalFabric(
        "kuka_allegro.yaml",
        1,
        "cpu",
        1.0 / 120.0,
        graph_capturable=False,
        robot_config_overrides={
            "kinematics_source": "urdf",
            "robot_dir_name": "kuka_allegro",
            "robot_name": "kuka_allegro",
        },
        fabric_param_overrides={"body_repulsion": {
            "collision_sphere_frames": list(spheres),
            "collision_sphere_radii": list(spheres.values()),
        }},
        **kwargs,
    )
    assert fabric.model.ground is True and fabric.model.device.is_cpu
    assert fabric.model.shape_count == (52 if choice is None else 0)
    assert fabric.num_joints == 23
    assert np.any(fabric.model.body_mass.numpy() > 0)
