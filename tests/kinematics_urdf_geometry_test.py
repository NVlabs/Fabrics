"""Geometry-free Newton kinematics retains the authored inertial/joint model."""

import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import warp as wp

newton = pytest.importorskip("newton")

from fabrics_sim.prod.import_urdf import parse_urdf_annotated  # noqa: E402


def _robot(tmp_path: Path, geometry: str) -> Path:
    links = []
    for index, name in enumerate(("root", "arm", "spacer", "tool"), start=2):
        links.append(f"""
          <link name="{name}">
            <inertial>
              <origin xyz="0.1 -0.2 0.3" rpy="0.2 0.3 -0.1"/>
              <mass value="{index}"/>
              <inertia ixx="0.3" ixy="0.01" ixz="0.02" iyy="0.4" iyz="0.03" izz="0.5"/>
            </inertial>
            {geometry}
          </link>
        """)
    path = tmp_path / "robot.urdf"
    path.write_text(f"""
      <robot name="kinematics_probe">
        {"".join(links)}
        <joint name="hinge" type="revolute">
          <parent link="root"/><child link="arm"/>
          <origin xyz="0.2 0.1 0.4" rpy="0.1 -0.2 0.3"/>
          <axis xyz="0 1 0"/><limit lower="-0.7" upper="1.2" effort="10" velocity="2"/>
        </joint>
        <joint name="fixed" type="fixed">
          <parent link="arm"/><child link="spacer"/><origin xyz="0 0 0.2"/>
        </joint>
        <joint name="slide" type="prismatic">
          <parent link="spacer"/><child link="tool"/>
          <axis xyz="1 0 0"/><limit lower="0.1" upper="0.8" effort="8" velocity="1"/>
        </joint>
        <transmission name="hinge_transmission">
          <type>transmission_interface/SimpleTransmission</type>
          <joint name="hinge"/><actuator name="drive"><mechanicalReduction>2</mechanicalReduction></actuator>
        </transmission>
      </robot>
    """)
    return path


@pytest.mark.parametrize("tag", ["collision", "visual"])
def test_geometry_free_import_never_resolves_missing_mesh(tmp_path: Path, tag: str) -> None:
    path = _robot(tmp_path, f'<{tag}><geometry><mesh filename="missing.stl"/></geometry></{tag}>')
    # Newton warns for missing files. Promote that warning so even a failed
    # attempt to access geometry makes the kinematics-only regression fail.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        builder = newton.ModelBuilder()
        info = parse_urdf_annotated(
            path, builder, wp.transform_identity(), include_collisions=False
        )
        assert builder.shape_count == 0
        assert info.cspace_names == ["hinge", "slide"]
        with pytest.raises(UserWarning, match="missing.stl.*does not exist"):
            parse_urdf_annotated(
                path, newton.ModelBuilder(), wp.transform_identity(), include_collisions=True
            )


def test_geometry_free_import_preserves_explicit_mass_inertia_and_joint_order(
    tmp_path: Path,
) -> None:
    path = _robot(
        tmp_path,
        """
        <collision><geometry><box size="0.2 0.3 0.4"/></geometry></collision>
        <visual><geometry><sphere radius="0.1"/></geometry></visual>
    """,
    )
    complete = newton.ModelBuilder()
    expected = parse_urdf_annotated(
        path, complete, wp.transform_identity(), include_collisions=True
    )
    stripped = newton.ModelBuilder()
    actual = parse_urdf_annotated(path, stripped, wp.transform_identity(), include_collisions=False)
    assert complete.shape_count == 8
    assert stripped.shape_count == 0
    assert vars(actual) == vars(expected)
    assert stripped.joint_label == complete.joint_label
    assert stripped.body_label == complete.body_label
    np.testing.assert_array_equal(stripped.body_mass, [2.0, 3.0, 4.0, 5.0])
    for name in (
        "body_mass",
        "body_inv_mass",
        "body_com",
        "body_inertia",
        "body_inv_inertia",
        "joint_type",
        "joint_parent",
        "joint_child",
        "joint_X_p",
        "joint_X_c",
        "joint_axis",
        "joint_limit_lower",
        "joint_limit_upper",
        "joint_q",
        "joint_qd",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(stripped, name)), np.asarray(getattr(complete, name))
        )
    # Verify native finalization works without derived mesh data, on CPU only.
    model = stripped.finalize("cpu")
    np.testing.assert_array_equal(model.body_mass.numpy(), [2.0, 3.0, 4.0, 5.0])


def test_geometry_filter_preserves_other_xml_and_default_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fabrics_sim.utils import warp_compat

    path = _robot(tmp_path, '<collision><geometry><box size="1 1 1"/></geometry></collision>')
    calls = []
    original = warp_compat.parse_urdf

    def record_source(
        source: str | Path,
        builder: newton.ModelBuilder,
        xform: wp.transform,
        *,
        floating: bool = False,
    ) -> None:
        calls.append(source)
        original(source, builder, xform, floating=floating)

    monkeypatch.setattr(warp_compat, "parse_urdf", record_source)
    parse_urdf_annotated(
        path, newton.ModelBuilder(), wp.transform_identity(), include_collisions=False
    )
    root = ET.fromstring(calls[0])
    expected = ET.parse(path).getroot()
    for tag in ("joint", "transmission"):
        assert [ET.tostring(element) for element in root.findall(tag)] == [
            ET.tostring(element) for element in expected.findall(tag)
        ]
    assert len(root.findall("link/inertial")) == 4
    parse_urdf_annotated(path, newton.ModelBuilder(), wp.transform_identity())
    assert calls[1] == path


def test_geometry_free_import_does_not_resolve_unused_material_texture(tmp_path: Path) -> None:
    path = _robot(tmp_path, '<visual><geometry><box size="1 1 1"/></geometry></visual>')
    root = ET.parse(path).getroot()
    material = ET.SubElement(root, "material", name="unused_texture")
    ET.SubElement(material, "texture", filename="missing_texture.png")
    ET.ElementTree(root).write(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        builder = newton.ModelBuilder()
        parse_urdf_annotated(path, builder, wp.transform_identity(), include_collisions=False)
        assert builder.shape_count == 0
        with pytest.raises(UserWarning, match="missing_texture.png.*does not exist"):
            parse_urdf_annotated(path, newton.ModelBuilder(), wp.transform_identity())


@pytest.mark.parametrize(
    "prefix", ["", " \n<?xml version='1.0'?>\n", "\ufeff<!-- note -->\n<?xml version='1.0'?>\n"]
)
def test_geometry_free_import_preserves_native_xml_string_input(
    tmp_path: Path, prefix: str
) -> None:
    path = _robot(tmp_path, '<collision><geometry><box size="1 1 1"/></geometry></collision>')
    xml = prefix + path.read_text()
    complete = newton.ModelBuilder()
    expected = parse_urdf_annotated(xml, complete, wp.transform_identity())
    stripped = newton.ModelBuilder()
    actual = parse_urdf_annotated(xml, stripped, wp.transform_identity(), include_collisions=False)
    assert complete.shape_count == 4
    assert stripped.shape_count == 0
    assert vars(actual) == vars(expected)
    np.testing.assert_array_equal(stripped.body_mass, complete.body_mass)


@pytest.mark.parametrize("scheme", ["package", "model"])
def test_geometry_free_import_preserves_native_robotics_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    pytest.importorskip("resolve_robotics_uri_py")
    package = tmp_path / "probe_robot"
    package.mkdir()
    _robot(package, '<collision><geometry><box size="1 1 1"/></geometry></collision>')
    monkeypatch.setenv("ROS_PACKAGE_PATH", str(tmp_path))
    monkeypatch.setenv("GZ_SIM_RESOURCE_PATH", str(tmp_path))
    source = f"{scheme}://probe_robot/robot.urdf"
    complete = newton.ModelBuilder()
    expected = parse_urdf_annotated(source, complete, wp.transform_identity())
    stripped = newton.ModelBuilder()
    actual = parse_urdf_annotated(
        source, stripped, wp.transform_identity(), include_collisions=False
    )
    assert complete.shape_count == 4
    assert stripped.shape_count == 0
    assert vars(actual) == vars(expected)
