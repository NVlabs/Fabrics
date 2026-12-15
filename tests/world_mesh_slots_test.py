"""CPU contracts for collision-world slot assignment."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel


def make_world(occupancy):
    world = WorldMeshesModel(
        batch_size=len(occupancy), max_objects_per_env=4, num_dynamic_slots=1, device="cpu"
    )
    world.mesh_indicator.copy_(torch.tensor(occupancy))
    world.mesh_ids.fill_(77)
    world.mesh_transforms.fill_(-9.0)
    mesh = SimpleNamespace(id=1234)
    world.geometry_registry = SimpleNamespace(
        get_mesh=lambda _: mesh, get_scale=lambda _: (1.0, 2.0, 3.0)
    )
    return world


def add_object(world, name="wall", env_index="all"):
    world.add_object(name, 9, wp.transform((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)), env_index)


def test_current_object_pose_uses_each_environments_assigned_slot() -> None:
    world = make_world([[1, 0, 0, 0], [0, 1, 0, 0]])
    add_object(world)
    world.set_transform("wall", 0, (4, 5, 6), (0, 0, 0, 1))
    world.set_transform("wall", 1, (-1, -2, -3), (0, 0, 1, 0))
    torch.testing.assert_close(
        world.get_object_transform("wall", env_index=0),
        torch.tensor([4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0]),
    )
    torch.testing.assert_close(
        world.get_object_transform("wall", env_index=1),
        torch.tensor([-1.0, -2.0, -3.0, 0.0, 0.0, 1.0, 0.0]),
    )


def test_all_env_assignment_exports_slots_once_without_scalar_reads(monkeypatch):
    world = make_world([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
    exports = []
    original_tolist = torch.Tensor.tolist

    def forbid_scalar_read(*args, **kwargs):
        raise AssertionError("all-env assignment must not read individual GPU slots")

    def export_slots(tensor):
        exports.append(tensor.shape)
        return original_tolist(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", forbid_scalar_read)
        patch.setattr(torch.Tensor, "nonzero", forbid_scalar_read)
        patch.setattr(torch.Tensor, "tolist", export_slots)
        add_object(world)

    assert exports == [torch.Size([3])]
    assert world._object_slot_map["wall"] == [(0, 1), (1, 0), (2, 2)]


@pytest.mark.parametrize(
    ("occupancy", "expected_slots"),
    [
        ([[0, 0, 0, 1], [0, 0, 0, 1]], [0, 0]),
        ([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], [1, 0, 2]),
        ([[0, 0, 0, 0]], [0]),
    ],
)
def test_all_env_assignment_preserves_fragmented_occupancy_and_reserved_band(occupancy, expected_slots):
    world = make_world(occupancy)
    before_indicator = world.mesh_indicator.clone()
    expected_indicator = before_indicator.clone()
    expected_ids = world.mesh_ids.clone()
    expected_transforms = world.mesh_transforms.clone()
    transform = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
    for row, slot in enumerate(expected_slots):
        expected_indicator[row, slot] = 1
        expected_ids[row, slot] = 1234
        expected_transforms[row, slot] = transform

    add_object(world)

    torch.testing.assert_close(world.mesh_indicator, expected_indicator)
    torch.testing.assert_close(world.mesh_ids, expected_ids)
    torch.testing.assert_close(world.mesh_transforms, expected_transforms)
    assert world._object_slot_map["wall"] == list(enumerate(expected_slots))


@pytest.mark.parametrize("first_full", [0, 1, 2])
def test_full_row_keeps_prior_writes_and_does_not_claim_dynamic_slots(first_full):
    occupancy = [[1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 0]]
    expected_slots = [1, 0, 2]
    occupancy[first_full] = [1, 1, 1, 0]
    world = make_world(occupancy)
    expected_indicator = world.mesh_indicator.clone()
    expected_ids = world.mesh_ids.clone()
    expected_transforms = world.mesh_transforms.clone()
    for row in range(first_full):
        slot = expected_slots[row]
        expected_indicator[row, slot] = 1
        expected_ids[row, slot] = 1234
        expected_transforms[row, slot] = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])

    with pytest.raises(ValueError) as error:
        add_object(world)

    assert str(error.value) == (
        f"No free YAML slot for object 'wall' in env {first_full}; "
        "yaml_slot_limit=3 is full. Increase max_objects_per_env or reduce num_dynamic_slots."
    )
    torch.testing.assert_close(world.mesh_indicator, expected_indicator)
    torch.testing.assert_close(world.mesh_ids, expected_ids)
    torch.testing.assert_close(world.mesh_transforms, expected_transforms)
    assert "wall" in world.objects
    assert "wall" not in world._object_slot_map


def test_all_env_assignment_observes_single_env_adds_and_live_occupancy_changes():
    world = make_world([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    add_object(world, "first", 0)
    add_object(world, "second", 2)
    add_object(world, "third", 2)
    # Slot visibility can change at runtime; allocation must read current tensors.
    world.mesh_indicator[2, 0] = 0
    add_object(world)
    assert world._object_slot_map["first"] == [(0, 0)]
    assert world._object_slot_map["second"] == [(2, 0)]
    assert world._object_slot_map["third"] == [(2, 1)]
    assert world._object_slot_map["wall"] == [(0, 1), (1, 0), (2, 0)]
    before = world.mesh_ids.clone()
    with pytest.raises(ValueError, match="Object already exists!"):
        add_object(world)
    torch.testing.assert_close(world.mesh_ids, before)


class RecordingRegistry:
    def __init__(self):
        self.calls = []
        self.meshes = {}
        self.scales = {}

    def register_object_type(self, kind, scale):
        self.calls.append((kind, scale))
        if kind == "broken":
            raise ValueError("Cannot register broken geometry")
        geometry_id = len(self.meshes)
        self.meshes[geometry_id] = SimpleNamespace(id=1000 + geometry_id)
        self.scales[geometry_id] = scale
        return geometry_id

    def get_mesh(self, geometry_id):
        return self.meshes[geometry_id]

    def get_scale(self, geometry_id):
        return self.scales[geometry_id]

    def get_mesh_id(self, geometry_id):
        return self.meshes[geometry_id].id


def world_entry(env_index, *, kind="box", transform="1.125 -2.35 3.7 0.1 0.2 0.3 0.9"):
    return {"type": kind, "scaling": "1.1 2.2 3.3", "transform": transform, "env_index": env_index}


def loading_world(occupancy):
    world = make_world(occupancy)
    world.geometry_registry = RecordingRegistry()
    return world


def scalar_load(world, entries):
    """Reference the existing public single-object behavior, including errors."""
    for name, entry in entries.items():
        geometry_id = world.geometry_registry.register_object_type(
            entry["type"], tuple(float(value) for value in entry["scaling"].split())
        )
        values = [float(value) for value in entry["transform"].split()]
        transform = wp.transform(p=(values[0], values[1], values[2]), q=(values[3], values[4], values[5], values[6]))
        world.add_object(name, geometry_id, transform, entry["env_index"])


WORLD_TENSORS = (
    "mesh_ids", "mesh_indicator", "mesh_transforms", "mesh_transforms_prev",
    "mesh_velocities", "reset_velocity_indicator",
)


def assert_same_world(actual, expected):
    for name in WORLD_TENSORS:
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
    assert actual._object_slot_map == expected._object_slot_map
    assert list(actual.objects) == list(expected.objects)
    assert actual.geometry_registry.calls == expected.geometry_registry.calls
    assert len(actual.geometry_registry.meshes) == len(expected.geometry_registry.meshes)
    for name, metadata in actual.objects.items():
        reference = expected.objects[name]
        assert metadata.keys() == reference.keys()
        for field in ("geometry_id", "object_scaling", "env_index"):
            assert metadata[field] == reference[field]
        assert tuple(metadata["transform"]) == tuple(reference["transform"])
        assert metadata["object_mesh"] is actual.geometry_registry.get_mesh(metadata["geometry_id"])
        assert metadata["object_mesh"].id == reference["object_mesh"].id


def test_world_load_exports_live_occupancy_once_without_scalar_reads(monkeypatch):
    occupancy = [[2, 0, 0, 9], [0, -1, 0, 1], [0, 0, 0, 0]]
    world, expected = loading_world(occupancy), loading_world(occupancy)
    entries = {"first": world_entry(0), "shared": world_entry("all"), "last": world_entry(2)}
    scalar_load(expected, entries)
    exports = []
    original_tolist = torch.Tensor.tolist

    def forbid_scalar_read(*args, **kwargs):
        raise AssertionError("Bulk world loading must not read individual GPU slots")

    def export_occupancy(tensor):
        exports.append(tuple(tensor.shape))
        return original_tolist(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", forbid_scalar_read)
        patch.setattr(torch.Tensor, "nonzero", forbid_scalar_read)
        patch.setattr(torch.Tensor, "tolist", export_occupancy)
        world.load_world(entries)
    assert exports == [(3, 3)]
    assert_same_world(world, expected)


@pytest.mark.parametrize("occupancy", [
    [[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 7]],
    [[2, 0, 0, 1], [0, -1, 0, 0], [0, 0, 0, 7]],
])
def test_world_load_keeps_order_geometry_ownership_and_target_storage(occupancy):
    world, expected = loading_world(occupancy), loading_world(occupancy)
    pointers = {name: getattr(world, name).data_ptr() for name in WORLD_TENSORS}
    entries = {"first": world_entry(0), "shared": world_entry("all"), "last": world_entry(2)}
    scalar_load(expected, entries)
    world.load_world(entries)
    assert_same_world(world, expected)
    assert len({id(data["object_mesh"]) for data in world.objects.values()}) == len(entries)
    assert pointers == {name: getattr(world, name).data_ptr() for name in WORLD_TENSORS}


def test_subsequent_load_observes_overrides_holes_and_preserves_velocity_state():
    world, expected = [loading_world([[0, 0, 0, 1]] * 3) for _ in range(2)]
    initial = {"shared": world_entry("all"), "other": world_entry(2)}
    world.load_world(initial)
    scalar_load(expected, initial)
    pointers = {name: getattr(world, name).data_ptr() for name in WORLD_TENSORS}
    for owner in (world, expected):
        geometry_id = owner.geometry_registry.register_object_type("override", (0.5, 0.6, 0.7))
        owner.register_override("shared", [0], geometry_id)
        owner.set_transform("shared", 0, (5, 6, 7), (0, 0, 0, 1))
        owner.update_velocities()
        owner.mesh_indicator[2, 0] = 0
        owner.mesh_velocities.fill_(11)
        owner.reset_velocity_indicator[1, 2] = 1
    entries = {"second": world_entry(1), "after_removal": world_entry("all")}
    world.load_world(entries)
    scalar_load(expected, entries)
    assert_same_world(world, expected)
    assert world._object_slot_map["after_removal"] == [(0, 1), (1, 2), (2, 0)]
    for owner in (world, expected):
        geometry_id = owner.geometry_registry.register_object_type("runtime", (1.0, 1.0, 1.0))
        owner.add_object("runtime", geometry_id, wp.transform((1, 2, 3), (0, 0, 0, 1)), 0)
        owner.set_transform("after_removal", "all", (8, 9, 10), (0, 0, 0, 1))
    assert_same_world(world, expected)
    assert pointers == {name: getattr(world, name).data_ptr() for name in WORLD_TENSORS}


@pytest.mark.parametrize("failure", ["registration", "parse", "duplicate", "scalar_full", "all_0", "all_1", "all_2"])
def test_world_load_failure_keeps_exact_completed_prefix(failure):
    occupancy = [[0, 0, 0, 0] for _ in range(3)]
    if failure.startswith("all_"):
        full_row = int(failure[-1])
        occupancy[full_row][:3] = [2, 2, 2]
        first_env = (full_row + 1) % 3
    else:
        first_env = 0
    if failure == "scalar_full":
        occupancy[1][:3] = [1, 1, 1]
    world, expected = loading_world(occupancy), loading_world(occupancy)
    if failure == "duplicate":
        for owner in (world, expected):
            scalar_load(owner, {"bad": world_entry(2)})
    bad = world_entry("all" if failure.startswith("all_") else 1)
    if failure == "registration":
        bad["type"] = "broken"
    elif failure == "parse":
        bad["transform"] = "1 2"
    entries = {"before": world_entry(first_env), "bad": bad, "unreached": world_entry(0)}
    with pytest.raises((ValueError, IndexError)) as reference_error:
        scalar_load(expected, entries)
    with pytest.raises(type(reference_error.value)) as actual_error:
        world.load_world(entries)
    assert str(actual_error.value) == str(reference_error.value)
    assert_same_world(world, expected)
    assert "unreached" not in world.objects


def test_empty_world_load_does_not_read_occupancy(monkeypatch):
    world = loading_world([[0, 0, 0, 0]])
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", lambda *args: pytest.fail("Empty world must not synchronize"))
        world.load_world(None)
        world.load_world({})
