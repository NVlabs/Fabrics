"""Collision-world meshes retain their geometry without reading URDF wrappers."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh

from fabrics_sim.utils.path_utils import get_object_urdf_path
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel


@pytest.mark.parametrize("kind", ("box", "cylinder", "sphere"))
@pytest.mark.parametrize("scale", ((1.0, 1.0, 1.0), (0.3, 1.2, 2.5)))
def test_world_mesh_matches_source_without_runtime_urdf(
    kind: str, scale: tuple[float, float, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = Path(get_object_urdf_path(kind))
    mesh = ET.parse(source).find(".//collision/geometry/mesh")
    reference = trimesh.load(source.parent / mesh.attrib["filename"], force="mesh")

    def reject_urdf(*args, **kwargs):
        raise AssertionError("Runtime must not parse a URDF")

    monkeypatch.setattr(ET, "parse", reject_urdf)
    world = WorldMeshesModel(
        1,
        2,
        "cpu",
        world_dict={
            "obstacle": {
                "type": kind,
                "scaling": " ".join(map(str, scale)),
                "transform": "0 0 0 0 0 0 1",
                "env_index": 0,
            }
        },
    )
    geometry_id = world.objects["obstacle"]["geometry_id"]
    actual = world.geometry_registry.get_mesh(geometry_id)
    expected_points = reference.vertices.astype(np.float32) * np.asarray(scale, dtype=np.float32)
    np.testing.assert_array_equal(actual.points.numpy(), expected_points)
    np.testing.assert_array_equal(actual.indices.numpy(), reference.faces.astype(np.int32).ravel())


def test_object_registrations_keep_independent_mutable_meshes() -> None:
    from fabrics_sim.worlds.geometry_registry import GeometryRegistry

    registry = GeometryRegistry("cpu")
    first = registry.register_object_type("box", (1.0, 1.0, 1.0))
    second = registry.register_object_type("box", (1.0, 1.0, 1.0))
    assert first != second
    assert registry.get_mesh(first).points.ptr != registry.get_mesh(second).points.ptr
    np.testing.assert_array_equal(
        registry.get_mesh(first).points.numpy(), registry.get_mesh(second).points.numpy()
    )


def test_unregistered_object_type_fails() -> None:
    from fabrics_sim.worlds.geometry_registry import GeometryRegistry

    with pytest.raises(KeyError, match="unregistered"):
        GeometryRegistry("cpu").register_object_type("unregistered", (1.0, 1.0, 1.0))
