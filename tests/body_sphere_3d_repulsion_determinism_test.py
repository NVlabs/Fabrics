"""Bitwise relaunch regression and frozen atomic-kernel equivalence checks."""

import sys
from pathlib import Path

import pytest
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fabrics_sim.fabric_terms.body_sphere_3d_repulsion import (  # noqa: E402
    BaseFabricRepulsion,
    CollisionResponse,
    eval_collision_response_func,
)
from fabrics_sim.utils.utils import initialize_warp  # noqa: E402
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel  # noqa: E402


# Frozen atomic reference: arithmetic is intentionally independent of the
# production kernels so missing contributions cannot pass equivalence checks.
@wp.kernel
def _atomic_env_collision_response(
    # inputs
    robot_body_points: wp.array(dtype=wp.vec3, ndim=2),
    robot_body_point_vels: wp.array(dtype=wp.vec3, ndim=2),
    sphere_radius: wp.array(dtype=float, ndim=2),
    object_mesh: wp.array(dtype=wp.uint64, ndim=2),
    object_indicator: wp.array(dtype=wp.uint64, ndim=2),
    object_transforms: wp.array(dtype=float, ndim=3),
    object_velocities: wp.array(dtype=float, ndim=3),
    max_depth: float,
    min_depth: float,
    engage_depth: float,
    breakaway_depth: float,
    metric_scalar: float,
    velocity_gate: bool,
    velocity_gate_sharpness: float,
    velocity_gate_offset: float,
    sphere_env_weights: wp.array(dtype=float, ndim=2),
    # outputs
    signed_sphere_distance: wp.array(dtype=float, ndim=2),
    weighted_signed_distance: wp.array(dtype=float, ndim=2),
    base_acceleration: wp.array(dtype=wp.vec3, ndim=2),
    metric_per_sphere: wp.array(dtype=float, ndim=4),
    collision_point_velocity: wp.array(dtype=wp.vec3, ndim=2),
):
    """Per-mesh sphere-vs-mesh collision response.

    Launch: 3D grid ``[batch, num_points, num_meshes]``. Each thread
    handles exactly one (batch, point, mesh) triple. ``object_indicator``
    gates empty slots.
    """
    batch_index, point_index, mesh_index = wp.tid()

    if object_indicator[batch_index, mesh_index] == wp.uint64(0):
        return

    # Transform sphere center from world space to mesh-local space.
    # Meshes are stored in body-local coords; the transform maps local -> world,
    # so we apply the inverse to go world -> local for the query.
    mesh_xform = wp.transform(
        wp.vec3(
            object_transforms[batch_index, mesh_index, 0],
            object_transforms[batch_index, mesh_index, 1],
            object_transforms[batch_index, mesh_index, 2],
        ),
        wp.quat(
            object_transforms[batch_index, mesh_index, 3],
            object_transforms[batch_index, mesh_index, 4],
            object_transforms[batch_index, mesh_index, 5],
            object_transforms[batch_index, mesh_index, 6],
        ),
    )
    inv_xform = wp.transform_inverse(mesh_xform)
    sphere_world = robot_body_points[batch_index, point_index]
    sphere_center_point = wp.transform_point(inv_xform, sphere_world)

    inside = float(0.0)
    f = int(0)
    bary_u = float(0.0)
    bary_v = float(0.0)

    got_dist = wp.mesh_query_point(
        object_mesh[batch_index, mesh_index],
        sphere_center_point,
        max_depth,
        inside,
        f,
        bary_u,
        bary_v,
    )
    if not got_dist:
        return

    closest_point_local = wp.mesh_eval_position(
        object_mesh[batch_index, mesh_index], f, bary_u, bary_v
    )
    closest_point = wp.transform_point(mesh_xform, closest_point_local)

    n = wp.normalize(closest_point - sphere_world)
    if inside < 0.0:
        n = -n

    # Signed distance. Positive is outside or 0, negative is inside.
    d = wp.length(closest_point - sphere_world) * wp.sign(inside)

    # Collision point velocity from object linear + angular velocity.
    # v_cp = v_linear + ω × (closest_point - object_center)
    obj_lin_vel = wp.vec3(
        object_velocities[batch_index, mesh_index, 0],
        object_velocities[batch_index, mesh_index, 1],
        object_velocities[batch_index, mesh_index, 2],
    )
    obj_ang_vel = wp.vec3(
        object_velocities[batch_index, mesh_index, 3],
        object_velocities[batch_index, mesh_index, 4],
        object_velocities[batch_index, mesh_index, 5],
    )
    obj_center = wp.vec3(
        object_transforms[batch_index, mesh_index, 0],
        object_transforms[batch_index, mesh_index, 1],
        object_transforms[batch_index, mesh_index, 2],
    )
    cp_vel = obj_lin_vel + wp.cross(obj_ang_vel, closest_point - obj_center)

    # Last-mesh-wins for the displayed cp_vel (matches previous behavior —
    # there is no dedup ordering across meshes for this write, so any active
    # mesh's contribution may be the one stored).
    collision_point_velocity[batch_index, point_index] = cp_vel

    sphere_vel = robot_body_point_vels[batch_index, point_index]
    dir_vel = wp.dot(n, cp_vel - sphere_vel)

    d_signed = d - sphere_radius[batch_index, point_index]
    d = wp.clamp(d_signed, min_depth, max_depth)

    wp.atomic_min(signed_sphere_distance, batch_index, point_index, d_signed)

    env_w = sphere_env_weights[batch_index, point_index]
    if env_w > 1.0e-6:
        safe_dist = wp.max(d_signed, min_depth)
        w_dist = safe_dist / (env_w * env_w * env_w + 1.0e-6)
        wp.atomic_min(weighted_signed_distance, batch_index, point_index, w_dist)
    # else: env_w ≈ 0, don't write — weighted distance stays at init (1e6)

    if d_signed <= engage_depth:
        # Velocity gate: smooth switch that tapers both acceleration and
        # metric when the sphere is retreating. The velocity_gate_offset
        # keeps the gate near 1.0 around dir_vel=0, preventing chatter from
        # the metric dropping to zero at the approach/retreat boundary.
        switch = float(1.0)
        if velocity_gate and d_signed > breakaway_depth:
            switch = 0.5 * (
                wp.tanh(-velocity_gate_sharpness * (dir_vel - velocity_gate_offset)) + 1.0
            )

        # Per-mesh distance weight is 1/d³: with the per-sphere Frobenius
        # normalize and accel_dir normalize downstream, this only affects
        # the direction when multiple meshes contribute to the same sphere
        # — making the resulting direction point more sharply at the closest
        # mesh, less diluted by far-but-in-engage_depth meshes.
        wp.atomic_add(
            base_acceleration,
            batch_index,
            point_index,
            metric_scalar * (1.0 / (d * d * d)) * n * switch * env_w,
        )

        point_metric = wp.outer(n, n) * metric_scalar * (1.0 / (d * d * d)) * switch * env_w
        for i in range(3):
            for j in range(3):
                wp.atomic_add(metric_per_sphere, batch_index, point_index, i, j, point_metric[i, j])


@wp.kernel
def _atomic_self_collision_response(
    # inputs
    robot_body_points: wp.array(dtype=wp.vec3, ndim=2),
    robot_body_point_vels: wp.array(dtype=wp.vec3, ndim=2),
    sphere_radius: wp.array(dtype=float, ndim=2),
    active_pair_indices: wp.array(dtype=int, ndim=2),  # (num_active_pairs, 2)
    min_depth: float,
    max_depth: float,
    engage_depth: float,
    breakaway_depth: float,
    metric_scalar: float,
    velocity_gate: bool,
    velocity_gate_sharpness: float,
    velocity_gate_offset: float,
    # outputs
    signed_sphere_distance: wp.array(dtype=float, ndim=2),
    weighted_signed_distance: wp.array(dtype=float, ndim=2),
    base_acceleration: wp.array(dtype=wp.vec3, ndim=2),
    metric_per_sphere: wp.array(dtype=float, ndim=4),
):
    """Sphere-vs-sphere self-collision response.

    Launch: 2D grid ``[batch, num_active_pairs]``. ``active_pair_indices``
    is the compact (num_active_pairs, 2) int table built once at
    construction from the nonzero entries of ``sphere_collision_matrix``.
    Each thread handles a single declared pair (i, j) exactly once and
    writes into both spheres' outputs.
    """
    batch_index, pair_index = wp.tid()

    point_index = active_pair_indices[pair_index, 0]
    second_point_index = active_pair_indices[pair_index, 1]

    point1_to_point2 = (
        robot_body_points[batch_index, second_point_index]
        - robot_body_points[batch_index, point_index]
    )
    n = wp.normalize(point1_to_point2)

    d_signed = (
        wp.length(point1_to_point2)
        - sphere_radius[batch_index, point_index]
        - sphere_radius[batch_index, second_point_index]
    )
    d = wp.clamp(d_signed, min_depth, max_depth)

    # Project robot point velocity along direction to closest collision.
    # Positive dir_vel means moving away from the paired sphere.
    dir_vel = -wp.dot(n, robot_body_point_vels[batch_index, point_index])

    # Save signed distance on BOTH spheres in the pair.
    wp.atomic_min(signed_sphere_distance, batch_index, point_index, d_signed)
    wp.atomic_min(weighted_signed_distance, batch_index, point_index, d_signed)
    wp.atomic_min(signed_sphere_distance, batch_index, second_point_index, d_signed)
    wp.atomic_min(weighted_signed_distance, batch_index, second_point_index, d_signed)

    if d_signed <= engage_depth:
        switch = float(1.0)
        if velocity_gate and d_signed > breakaway_depth:
            switch = 0.5 * (
                wp.tanh(-velocity_gate_sharpness * (dir_vel - velocity_gate_offset)) + 1.0
            )

        # Per-pair distance weight is 1/d³ — same rationale as env-collision.
        wp.atomic_add(
            base_acceleration,
            batch_index,
            point_index,
            metric_scalar * (1.0 / (d * d * d)) * n * switch,
        )
        wp.atomic_add(
            base_acceleration,
            batch_index,
            second_point_index,
            metric_scalar * (1.0 / (d * d * d)) * (-n) * switch,
        )

        point_metric = wp.outer(n, n) * metric_scalar * (1.0 / (d * d * d)) * switch
        point_metric2 = wp.outer(-n, -n) * metric_scalar * (1.0 / (d * d * d)) * switch
        for i in range(3):
            for j in range(3):
                wp.atomic_add(metric_per_sphere, batch_index, point_index, i, j, point_metric[i, j])
                wp.atomic_add(
                    metric_per_sphere, batch_index, second_point_index, i, j, point_metric2[i, j]
                )


def _launch_atomic_kernels(point_positions, point_velocities, allocated_data):
    """
    Prepare buffers and launch the two collision-response kernels:
    _atomic_env_collision_response then _atomic_self_collision_response.

    :param point_positions: ``(B, num_body_points)`` warp vec3 array, sphere positions
    :param point_velocities: ``(B, num_body_points)`` warp vec3 array, sphere velocities
    :param allocated_data: dict of allocated buffers and parameters
    """

    batch_size = allocated_data["batch_size"]
    num_points = allocated_data["num_points"]
    num_meshes = allocated_data["object_mesh"].shape[1]
    active_pair_indices = allocated_data["active_pair_indices"]
    num_active_pairs = active_pair_indices.shape[0] if active_pair_indices is not None else 0

    # Reset output buffers.
    signed_sphere_distance = wp.torch.to_torch(allocated_data["signed_sphere_distance"])
    signed_sphere_distance.zero_().add_(1e6)
    allocated_data["signed_sphere_distance"] = wp.torch.from_torch(signed_sphere_distance)

    weighted_signed_distance = wp.torch.to_torch(allocated_data["weighted_signed_distance"])
    weighted_signed_distance.zero_().add_(1e6)
    allocated_data["weighted_signed_distance"] = wp.torch.from_torch(weighted_signed_distance)

    metric_per_sphere = wp.torch.to_torch(allocated_data["metric_per_sphere"])
    metric_per_sphere.zero_()
    allocated_data["metric_per_sphere"] = wp.torch.from_torch(metric_per_sphere)

    base_acceleration = wp.torch.to_torch(allocated_data["base_acceleration"])
    base_acceleration.zero_()
    allocated_data["base_acceleration"] = wp.torch.from_torch(base_acceleration, dtype=wp.vec3)

    cp_vel = wp.torch.to_torch(allocated_data["collision_point_velocity"])
    cp_vel.zero_()
    allocated_data["collision_point_velocity"] = wp.torch.from_torch(cp_vel, dtype=wp.vec3)

    # Env-collision: one thread per (batch, sphere, mesh). Skip launch if no
    # meshes (empty world) to avoid launching a 0-sized dim.
    if num_meshes > 0:
        wp.launch(
            kernel=_atomic_env_collision_response,
            dim=[batch_size, num_points, num_meshes],
            inputs=[
                point_positions,
                point_velocities,
                allocated_data["sphere_radius"],
                allocated_data["object_mesh"],
                allocated_data["object_indicator"],
                allocated_data["object_transforms"],
                allocated_data["object_velocities"],
                allocated_data["max_depth"],
                allocated_data["min_depth"],
                allocated_data["engage_depth"],
                allocated_data["breakaway_depth"],
                allocated_data["metric_scalar"],
                allocated_data["velocity_gate"],
                allocated_data["velocity_gate_sharpness"],
                allocated_data["velocity_gate_offset"],
                allocated_data["sphere_env_weights"],
            ],
            outputs=[
                allocated_data["signed_sphere_distance"],
                allocated_data["weighted_signed_distance"],
                allocated_data["base_acceleration"],
                allocated_data["metric_per_sphere"],
                allocated_data["collision_point_velocity"],
            ],
            device=allocated_data["device"],
        )

    # Self-collision: one thread per declared pair (i, j). Skip launch if no
    # pairs declared (robot has no self-collision rules).
    if num_active_pairs > 0:
        wp.launch(
            kernel=_atomic_self_collision_response,
            dim=[batch_size, num_active_pairs],
            inputs=[
                point_positions,
                point_velocities,
                allocated_data["sphere_radius"],
                active_pair_indices,
                allocated_data["min_depth"],
                allocated_data["max_depth"],
                allocated_data["engage_depth"],
                allocated_data["breakaway_depth"],
                allocated_data["metric_scalar"],
                allocated_data["velocity_gate"],
                allocated_data["velocity_gate_sharpness"],
                allocated_data["velocity_gate_offset"],
            ],
            outputs=[
                allocated_data["signed_sphere_distance"],
                allocated_data["weighted_signed_distance"],
                allocated_data["base_acceleration"],
                allocated_data["metric_per_sphere"],
            ],
            device=allocated_data["device"],
        )


@pytest.fixture(scope="module")
def collision_inputs() -> tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Many simultaneous contributions, without near-zero distance singularities."""
    if not torch.cuda.is_available():
        pytest.skip("Collision determinism requires CUDA")
    initialize_warp("0")
    device = "cuda:0"
    generator = torch.Generator(device=device).manual_seed(0)
    axis = torch.linspace(-0.3, 0.3, 4, device=device)
    grid = torch.cartesian_prod(axis, axis, axis)
    positions = grid.unsqueeze(0).repeat(512, 1, 1)
    positions += 0.01 * torch.rand(positions.shape, generator=generator, device=device)
    velocities = 0.04 * torch.randn(positions.shape, generator=generator, device=device)
    radii = 0.02 + 0.01 * torch.rand((512, 64), generator=generator, device=device)
    world_dict = {}
    for index, (x, y, z) in enumerate(
        [(x, y, z) for x in (-0.65, 0.65) for y in (-0.65, 0.65) for z in (-0.65, 0.65)]
    ):
        world_dict[f"box_{index}"] = {
            "type": "box",
            "transform": f"{x} {y} {z} 0 0 0 1",
            "scaling": f"{0.10 + index * 0.005} 0.12 0.14",
            "env_index": "all",
        }
    world = WorldMeshesModel(
        batch_size=512, max_objects_per_env=20, device=device, world_dict=world_dict
    )
    return world, positions, velocities, radii


def _make_repulsion(
    collision_inputs: tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor],
    mode: str,
) -> tuple[BaseFabricRepulsion, wp.array, wp.array, torch.Tensor]:
    world, positions, velocities, radii = collision_inputs
    batch_size, num_spheres = radii.shape
    collision_matrix = torch.triu(
        torch.ones((num_spheres, num_spheres), device="cuda:0"), diagonal=1
    )
    if mode == "env":
        collision_matrix.zero_()
    if mode == "sparse":
        collision_matrix.zero_()
        collision_matrix[0, 3] = 1
        collision_matrix[5, 0] = 1
        collision_matrix[3, 5] = 1
    params = {
        "max_depth": 5.0,
        "min_depth": 0.001,
        "engage_depth": 1.0,
        "breakaway_depth": 0.0,
        "metric_scalar": 1.0,
        "velocity_gate": True,
        "velocity_gate_sharpness": 1000.0,
        "velocity_gate_offset": 0.016,
    }
    repulsion = BaseFabricRepulsion(params, batch_size, radii, collision_matrix, "cuda:0")
    mesh, indicator, transforms, object_velocities = world.get_object_ids()
    if mode == "self":
        indicator = wp.zeros_like(indicator)
    repulsion.allocated_data.update(
        object_mesh=mesh,
        object_indicator=indicator,
        object_transforms=transforms,
        object_velocities=object_velocities,
    )
    pairs = collision_matrix.nonzero().to(torch.int32).contiguous()
    return (
        repulsion,
        wp.from_torch(positions, dtype=wp.vec3),
        wp.from_torch(velocities, dtype=wp.vec3),
        pairs,
    )


def _outputs(repulsion: BaseFabricRepulsion) -> dict[str, torch.Tensor]:
    torch.cuda.synchronize()
    return {
        name: wp.to_torch(repulsion.allocated_data[name]).clone()
        for name in (
            "base_acceleration",
            "metric_per_sphere",
            "signed_sphere_distance",
            "weighted_signed_distance",
            "collision_point_velocity",
        )
    }


def _set_distinct_mesh_velocities(repulsion: BaseFabricRepulsion) -> torch.Tensor:
    """Distinct linear velocities expose mesh-selection races without angular terms."""
    mesh_velocities = wp.to_torch(repulsion.allocated_data["object_velocities"]).clone()
    slots = torch.arange(1, mesh_velocities.shape[1] + 1, device=mesh_velocities.device)
    mesh_velocities[:, :, :3] = slots[None, :, None] * torch.tensor(
        [0.001, -0.002, 0.003], device=mesh_velocities.device
    )
    repulsion.allocated_data["object_velocities"] = wp.from_torch(mesh_velocities)
    return mesh_velocities


@pytest.mark.parametrize("mode", ["env", "self", "both"])
def test_collision_determinism(
    collision_inputs: tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor],
    mode: str,
) -> None:
    repulsion, positions, velocities, _ = _make_repulsion(collision_inputs, mode)
    _set_distinct_mesh_velocities(repulsion)
    eval_collision_response_func(positions, velocities, repulsion.allocated_data)
    expected = _outputs(repulsion)
    for name in ("base_acceleration", "metric_per_sphere"):
        assert torch.isfinite(expected[name]).all()
        assert torch.count_nonzero(expected[name]) > 0
    if mode != "self":
        assert torch.count_nonzero(expected["collision_point_velocity"]) > 0
    mismatches = []
    for launch in range(1, 20):
        eval_collision_response_func(positions, velocities, repulsion.allocated_data)
        actual = _outputs(repulsion)
        for name, value in actual.items():
            if not torch.equal(value, expected[name]):
                mismatches.append(
                    f"{mode}, launch {launch + 1}, {name}: "
                    f"max abs difference {(value - expected[name]).abs().max().item()}"
                )
    assert not mismatches, "\n".join(mismatches)


@pytest.mark.parametrize("last_mesh_out_of_range", [False, True])
def test_collision_point_velocity_last_queried_slot(
    collision_inputs: tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor],
    last_mesh_out_of_range: bool,
) -> None:
    repulsion, positions, velocities, _ = _make_repulsion(collision_inputs, "env")
    mesh_velocities = _set_distinct_mesh_velocities(repulsion)
    indicator = wp.to_torch(repulsion.allocated_data["object_indicator"])
    assert (indicator[:, :8] != 0).all()
    assert (indicator[:, 8:] == 0).all()
    expected_slot = 7
    if last_mesh_out_of_range:
        transforms = wp.to_torch(repulsion.allocated_data["object_transforms"]).clone()
        transforms[:, 7, 0] = 100.0
        repulsion.allocated_data["object_transforms"] = wp.from_torch(transforms)
        expected_slot = 6
    eval_collision_response_func(positions, velocities, repulsion.allocated_data)
    actual = _outputs(repulsion)["collision_point_velocity"]
    expected = mesh_velocities[:, expected_slot, :3].unsqueeze(1).expand_as(actual)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("mode", ["env", "self", "both", "sparse"])
def test_collision_equivalence(
    collision_inputs: tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor],
    mode: str,
) -> None:
    repulsion, positions, velocities, pairs = _make_repulsion(collision_inputs, mode)
    if mode == "sparse":
        repulsion.sphere_weights[:, ::3] = 0.0
        repulsion.sphere_weights[:, 1::3] = 0.5
    eval_collision_response_func(positions, velocities, repulsion.allocated_data)
    actual = _outputs(repulsion)
    repulsion.allocated_data["active_pair_indices"] = wp.from_torch(pairs)
    _launch_atomic_kernels(positions, velocities, repulsion.allocated_data)
    expected = _outputs(repulsion)
    for name in ("base_acceleration", "metric_per_sphere"):
        torch.testing.assert_close(actual[name], expected[name], atol=3.9e-3, rtol=0)
    for name in ("signed_sphere_distance", "weighted_signed_distance"):
        assert torch.equal(actual[name], expected[name]), name


@pytest.mark.parametrize("mode", ["env", "self", "both"])
@pytest.mark.parametrize(
    "output_name,output_index", [("base_acceleration", 2), ("signed_sphere_distance", 0)]
)
def test_collision_gradient_equivalence(
    collision_inputs: tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor],
    mode: str,
    output_name: str,
    output_index: int,
) -> None:
    """Compare public autograd to the original atomic kernels' seeded Warp adjoint."""
    world, positions, velocities, radii = collision_inputs
    small_positions = positions[:2, :6].clone().requires_grad_()
    small_velocities = velocities[:2, :6].clone().requires_grad_()
    small_radii = radii[:2, :6].contiguous()
    small_inputs = (world, small_positions, small_velocities, small_radii)
    repulsion, _, _, _ = _make_repulsion(small_inputs, mode)
    outputs = CollisionResponse.apply(small_positions, small_velocities, repulsion.allocated_data)
    output = outputs[output_index]
    seed = torch.linspace(-0.5, 0.5, output.numel(), device=output.device).reshape_as(output)
    # Warp may consume the adjoint buffer while replaying stores backwards.
    actual = torch.autograd.grad(output, (small_positions, small_velocities), grad_outputs=seed.clone())

    reference_inputs = (
        world,
        small_positions.detach().clone().requires_grad_(),
        small_velocities.detach().clone().requires_grad_(),
        small_radii,
    )
    reference, positions_wp, velocities_wp, pairs = _make_repulsion(reference_inputs, mode)
    reference.allocated_data["active_pair_indices"] = wp.from_torch(pairs)
    with wp.Tape() as tape:
        _launch_atomic_kernels(positions_wp, velocities_wp, reference.allocated_data)
    output_wp = reference.allocated_data[output_name]
    tape.backward(grads={output_wp: wp.from_torch(seed.clone(), dtype=output_wp.dtype)})
    torch.cuda.synchronize()
    expected = (
        wp.to_torch(tape.gradients[positions_wp]),
        wp.to_torch(tape.gradients[velocities_wp]),
    )
    assert torch.count_nonzero(expected[0]) > 0
    if output_name == "base_acceleration":
        assert torch.count_nonzero(expected[1]) > 0
    for actual_grad, expected_grad in zip(actual, expected, strict=True):
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual_grad, expected_grad, atol=3.9e-3, rtol=0)


@pytest.mark.parametrize("matrix_shape", [(4, 4), (8, 4), (4, 8), (8,)])
def test_collision_matrix_shape_rejected(matrix_shape: tuple[int, ...]) -> None:
    params = {
        "max_depth": 5.0,
        "min_depth": 0.001,
        "engage_depth": 1.0,
        "breakaway_depth": 0.0,
        "metric_scalar": 1.0,
        "velocity_gate": False,
        "velocity_gate_sharpness": 1.0,
        "velocity_gate_offset": 0.0,
    }
    with pytest.raises(ValueError, match="collision_matrix must be a square"):
        BaseFabricRepulsion(
            params, 1, torch.ones(1, 8), torch.zeros(matrix_shape, dtype=torch.int64), "cpu"
        )


def _self_repulsion_with_matrix(
    collision_inputs: tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor],
    collision_matrix: torch.Tensor,
    radii: torch.Tensor,
) -> tuple[BaseFabricRepulsion, wp.array, wp.array]:
    """A repulsion over the fixture's spheres with the given pairs and radii, no meshes."""
    world, positions, velocities, _ = collision_inputs
    params = {
        "max_depth": 5.0,
        "min_depth": 0.001,
        "engage_depth": 1.0,
        "breakaway_depth": 0.0,
        "metric_scalar": 1.0,
        "velocity_gate": True,
        "velocity_gate_sharpness": 1000.0,
        "velocity_gate_offset": 0.016,
    }
    repulsion = BaseFabricRepulsion(params, radii.shape[0], radii, collision_matrix, "cuda:0")
    mesh, indicator, transforms, object_velocities = world.get_object_ids()
    repulsion.allocated_data.update(
        object_mesh=mesh,
        object_indicator=wp.zeros_like(indicator),
        object_transforms=transforms,
        object_velocities=object_velocities,
    )
    return (
        repulsion,
        wp.from_torch(positions, dtype=wp.vec3),
        wp.from_torch(velocities, dtype=wp.vec3),
    )


def test_disabled_sphere_takes_part_in_no_self_collision_pair(
    collision_inputs: tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """A sphere at radius 0 neither repels its declared partners nor reports a collision.

    Pairs (0, 3), (0, 5) and (3, 5) are declared. With sphere 0 disabled, spheres 3 and 5 must
    see exactly the (3, 5) pair, and sphere 0 nothing.
    """
    _, _, _, radii = collision_inputs
    num_spheres = radii.shape[1]
    three_pairs = torch.zeros((num_spheres, num_spheres), device="cuda:0")
    three_pairs[0, 3] = three_pairs[0, 5] = three_pairs[3, 5] = 1
    one_pair = torch.zeros_like(three_pairs)
    one_pair[3, 5] = 1
    disabled = radii.clone()
    disabled[:, 0] = 0.0

    with_pairs, positions, velocities = _self_repulsion_with_matrix(
        collision_inputs, three_pairs, disabled
    )
    eval_collision_response_func(positions, velocities, with_pairs.allocated_data)
    actual = _outputs(with_pairs)
    reference_repulsion, positions, velocities = _self_repulsion_with_matrix(
        collision_inputs, one_pair, disabled
    )
    eval_collision_response_func(positions, velocities, reference_repulsion.allocated_data)
    reference = _outputs(reference_repulsion)

    # The disabled sphere's partners respond only to each other.
    assert torch.count_nonzero(reference["base_acceleration"][:, [3, 5]]) > 0
    for name in (
        "base_acceleration",
        "metric_per_sphere",
        "signed_sphere_distance",
        "weighted_signed_distance",
    ):
        torch.testing.assert_close(actual[name], reference[name], rtol=0, atol=0)
    # The disabled sphere itself accelerates nowhere.
    own_acceleration = actual["base_acceleration"][:, 0]
    assert torch.equal(own_acceleration, torch.zeros_like(own_acceleration))


def test_disabled_sphere_meets_no_environment_mesh(
    collision_inputs: tuple[WorldMeshesModel, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """A sphere at radius 0 inside a world box neither accelerates nor reports a collision.

    Sphere 0 sits at the centre of the fixture's first box, in collision while enabled. Disabled,
    its outputs keep the launcher's no-collision values and the other spheres respond as before.
    """
    world, positions, velocities, radii = collision_inputs
    inside = positions.clone()
    inside[:, 0] = torch.tensor([-0.65, -0.65, -0.65], device=positions.device)
    disabled = radii.clone()
    disabled[:, 0] = 0.0

    enabled_repulsion, positions_wp, velocities_wp, _ = _make_repulsion(
        (world, inside, velocities, radii), "env"
    )
    eval_collision_response_func(positions_wp, velocities_wp, enabled_repulsion.allocated_data)
    reference = _outputs(enabled_repulsion)
    assert (reference["signed_sphere_distance"][:, 0] < 0.0).all()
    assert torch.count_nonzero(reference["base_acceleration"][:, 0]) > 0

    disabled_repulsion, positions_wp, velocities_wp, _ = _make_repulsion(
        (world, inside, velocities, disabled), "env"
    )
    eval_collision_response_func(positions_wp, velocities_wp, disabled_repulsion.allocated_data)
    actual = _outputs(disabled_repulsion)

    # The disabled sphere keeps the launcher's reset values: the no-collision distance sentinels
    # and zero acceleration, metric and collision point velocity.
    for name in ("signed_sphere_distance", "weighted_signed_distance"):
        assert torch.equal(actual[name][:, 0], torch.full_like(actual[name][:, 0], 1.0e6)), name
    for name in ("base_acceleration", "metric_per_sphere", "collision_point_velocity"):
        assert not actual[name][:, 0].any(), name
    # The other spheres respond as with sphere 0 enabled.
    for name, value in actual.items():
        torch.testing.assert_close(value[:, 1:], reference[name][:, 1:], rtol=0, atol=0)
