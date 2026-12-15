# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.


import torch
import warp as wp

from fabrics_sim.fabric_terms.fabric_term import BaseFabricTerm

# Collision response is split into two kernels. Both launch one thread per
# (batch, sphere): that thread owns every output element of its sphere, sums
# its contributions into locals in a fixed order and writes each output once.
# There are no atomics, so two launches over the same inputs are bitwise
# identical (float32 addition is not associative; an atomic_add summation
# order follows the GPU scheduler and differs launch to launch — see
# tests/body_sphere_3d_repulsion_determinism_test.py).
#
#   env_collision_response  — 2D grid [batch, num_points]. The thread loops
#       over the mesh slots in ascending order; ``object_indicator`` gates
#       empty slots.
#
#   self_collision_response — 2D grid [batch, num_points]. The thread loops
#       over its sphere's declared partners through a CSR built once at
#       construction from the nonzero entries of the collision matrix
#       (``self_partner_offsets`` / ``self_partner_indices`` /
#       ``self_partner_is_first``), in declared-pair order. Each declared
#       pair (i, j) is evaluated once from each side with the same
#       arithmetic as a single pair thread would use (``is_first`` says
#       which side this sphere is on). Historical note: before the pair
#       table existed the self-collision branch lived in the env grid and
#       fired num_meshes times per pair; the pair table fixed that, and the
#       per-robot tuning compensates (see ``self_collision_strength_scale``).


@wp.kernel
def env_collision_response(
    # inputs
    robot_body_points: wp.array(dtype=wp.vec3, ndim=2),
    robot_body_point_vels: wp.array(dtype=wp.vec3, ndim=2),
    sphere_radius: wp.array(dtype=float, ndim=2),
    object_mesh: wp.array(dtype=wp.uint64, ndim=2),
    object_indicator: wp.array(dtype=wp.uint64, ndim=2),
    object_transforms: wp.array(dtype=float, ndim=3),
    object_velocities: wp.array(dtype=float, ndim=3),
    num_meshes: int,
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
    collision_point_velocity: wp.array(dtype=wp.vec3, ndim=2)):
    """Sphere-vs-mesh collision response, one thread per sphere.

    Launch: 2D grid ``[batch, num_points]``. The thread visits the
    ``num_meshes`` slots in ascending order (``object_indicator`` gates
    empty ones), accumulates its sphere's acceleration, metric and minimum
    distances in locals and writes each output element exactly once. Fixed
    summation order, no atomics: bitwise reproducible run to run.
    """
    batch_index, point_index = wp.tid()

    sphere_world = robot_body_points[batch_index, point_index]
    sphere_vel = robot_body_point_vels[batch_index, point_index]
    radius = sphere_radius[batch_index, point_index]
    env_w = sphere_env_weights[batch_index, point_index]

    # A sphere disabled through set_sphere_radius (radius 0) meets no mesh: left in, its centre
    # inside a mesh would report a collision. The launcher's reset values stay in its outputs.
    if radius <= 0.0:
        return

    # Per-sphere accumulators. The distance buffers arrive reset to their
    # "no collision" sentinel by the launcher; start from that value.
    accel = wp.vec3(0.0, 0.0, 0.0)
    metric = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sd = signed_sphere_distance[batch_index, point_index]
    wsd = weighted_signed_distance[batch_index, point_index]
    cp_vel_out = collision_point_velocity[batch_index, point_index]

    for mesh_index in range(num_meshes):
        if object_indicator[batch_index, mesh_index] != wp.uint64(0):
            # Transform sphere center from world space to mesh-local space.
            # Meshes are stored in body-local coords; the transform maps
            # local -> world, so we apply the inverse to go world -> local
            # for the query.
            mesh_xform = wp.transform(
                wp.vec3(object_transforms[batch_index, mesh_index, 0],
                        object_transforms[batch_index, mesh_index, 1],
                        object_transforms[batch_index, mesh_index, 2]),
                wp.quat(object_transforms[batch_index, mesh_index, 3],
                        object_transforms[batch_index, mesh_index, 4],
                        object_transforms[batch_index, mesh_index, 5],
                        object_transforms[batch_index, mesh_index, 6]))
            inv_xform = wp.transform_inverse(mesh_xform)
            sphere_center_point = wp.transform_point(inv_xform, sphere_world)

            inside = float(0.)
            f = int(0)
            bary_u = float(0.)
            bary_v = float(0.)

            got_dist = wp.mesh_query_point(object_mesh[batch_index, mesh_index],
                                           sphere_center_point, max_depth,
                                           inside, f, bary_u, bary_v)
            if got_dist:
                closest_point_local = wp.mesh_eval_position(
                    object_mesh[batch_index, mesh_index], f, bary_u, bary_v)
                closest_point = wp.transform_point(mesh_xform, closest_point_local)

                n = wp.normalize(closest_point - sphere_world)
                if inside < 0.0:
                    n = -n

                # Signed distance. Positive is outside or 0, negative is inside.
                d = wp.length(closest_point - sphere_world) * wp.sign(inside)

                # Collision point velocity from object linear + angular velocity.
                # v_cp = v_linear + ω × (closest_point - object_center)
                obj_lin_vel = wp.vec3(object_velocities[batch_index, mesh_index, 0],
                                      object_velocities[batch_index, mesh_index, 1],
                                      object_velocities[batch_index, mesh_index, 2])
                obj_ang_vel = wp.vec3(object_velocities[batch_index, mesh_index, 3],
                                      object_velocities[batch_index, mesh_index, 4],
                                      object_velocities[batch_index, mesh_index, 5])
                obj_center = wp.vec3(object_transforms[batch_index, mesh_index, 0],
                                     object_transforms[batch_index, mesh_index, 1],
                                     object_transforms[batch_index, mesh_index, 2])
                cp_vel = obj_lin_vel + wp.cross(obj_ang_vel, closest_point - obj_center)

                dir_vel = wp.dot(n, cp_vel - sphere_vel)

                d_signed = d - radius
                d = wp.clamp(d_signed, min_depth, max_depth)

                # Stored collision-point velocity: last hit wins, i.e. the
                # highest occupied slot within max_depth. The atomic kernel
                # left this choice to the scheduler; the policy is kept and
                # made deterministic here. Selecting the nearest mesh instead
                # would change the damping input wherever several moving
                # meshes overlap one sphere, a separate behaviour decision.
                cp_vel_out = cp_vel

                sd = wp.min(sd, d_signed)

                if env_w > 1.0e-6:
                    safe_dist = wp.max(d_signed, min_depth)
                    w_dist = safe_dist / (env_w * env_w * env_w + 1.0e-6)
                    wsd = wp.min(wsd, w_dist)
                # else: env_w ≈ 0, don't write — weighted distance stays at init (1e6)

                if d_signed <= engage_depth:
                    # Velocity gate: smooth switch that tapers both
                    # acceleration and metric when the sphere is retreating.
                    # The velocity_gate_offset keeps the gate near 1.0 around
                    # dir_vel=0, preventing chatter from the metric dropping
                    # to zero at the approach/retreat boundary.
                    switch = float(1.)
                    if velocity_gate and d_signed > breakaway_depth:
                        switch = 0.5 * (wp.tanh(-velocity_gate_sharpness*(dir_vel - velocity_gate_offset)) + 1.)

                    # Per-mesh distance weight is 1/d³: with the per-sphere
                    # Frobenius normalize and accel_dir normalize downstream,
                    # this only affects the direction when multiple meshes
                    # contribute to the same sphere — making the resulting
                    # direction point more sharply at the closest mesh, less
                    # diluted by far-but-in-engage_depth meshes.
                    accel = accel + metric_scalar * (1./(d*d*d)) * n * switch * env_w
                    metric = metric + wp.outer(n, n) * metric_scalar * (1./(d*d*d)) * switch * env_w

    signed_sphere_distance[batch_index, point_index] = sd
    weighted_signed_distance[batch_index, point_index] = wsd
    collision_point_velocity[batch_index, point_index] = cp_vel_out
    base_acceleration[batch_index, point_index] = accel
    for i in range(3):
        for j in range(3):
            metric_per_sphere[batch_index, point_index, i, j] = metric[i, j]


@wp.kernel
def self_collision_response(
    # inputs
    robot_body_points: wp.array(dtype=wp.vec3, ndim=2),
    robot_body_point_vels: wp.array(dtype=wp.vec3, ndim=2),
    sphere_radius: wp.array(dtype=float, ndim=2),
    self_partner_offsets: wp.array(dtype=int, ndim=1),   # (num_points + 1,)
    self_partner_indices: wp.array(dtype=int, ndim=1),   # (2 * num_pairs,)
    self_partner_is_first: wp.array(dtype=int, ndim=1),  # (2 * num_pairs,)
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
    metric_per_sphere: wp.array(dtype=float, ndim=4)):
    """Sphere-vs-sphere self-collision response, one thread per sphere.

    Launch: 2D grid ``[batch, num_points]``. The thread walks its sphere's
    partners ``self_partner_indices[offsets[p]:offsets[p + 1]]`` (CSR built
    once at construction, declared-pair order). For each declared pair
    (first, second) the arithmetic is the single-pair formula — direction
    ``first -> second``, gate velocity of ``first`` — and this sphere takes
    the ``first`` side when ``self_partner_is_first`` is 1, else the
    ``second`` side (negated direction). Accumulates in locals and writes
    each output element exactly once. Fixed order, no atomics.
    """
    batch_index, point_index = wp.tid()

    start = self_partner_offsets[point_index]
    end = self_partner_offsets[point_index + 1]

    # A sphere with no declared partner has nothing to add: leave the env
    # kernel's values in place instead of copying ten elements onto
    # themselves. (Warp lowers a kernel-level return to a label jump in the
    # adjoint, so the backward pass stays valid.)
    if start == end:
        return

    # This kernel runs after env_collision_response on the same buffers:
    # start from the env sums (zeros when there was no env response) and
    # append the self-pair terms in declared order, as the pair kernel's
    # atomic adds did — but in a fixed order.
    accel = base_acceleration[batch_index, point_index]
    metric = wp.mat33(
        metric_per_sphere[batch_index, point_index, 0, 0],
        metric_per_sphere[batch_index, point_index, 0, 1],
        metric_per_sphere[batch_index, point_index, 0, 2],
        metric_per_sphere[batch_index, point_index, 1, 0],
        metric_per_sphere[batch_index, point_index, 1, 1],
        metric_per_sphere[batch_index, point_index, 1, 2],
        metric_per_sphere[batch_index, point_index, 2, 0],
        metric_per_sphere[batch_index, point_index, 2, 1],
        metric_per_sphere[batch_index, point_index, 2, 2])
    sd = signed_sphere_distance[batch_index, point_index]
    wsd = weighted_signed_distance[batch_index, point_index]

    for k in range(start, end):
        partner_index = self_partner_indices[k]
        first_index = point_index
        second_index = partner_index
        if self_partner_is_first[k] == 0:
            first_index = partner_index
            second_index = point_index

        # A sphere disabled through set_sphere_radius (radius 0) takes part in no pair: left
        # in, it would act as a point obstacle on its partner and report a collision.
        if sphere_radius[batch_index, first_index] > 0.0 and \
                sphere_radius[batch_index, second_index] > 0.0:
            point1_to_point2 = robot_body_points[batch_index, second_index] - \
                               robot_body_points[batch_index, first_index]
            n = wp.normalize(point1_to_point2)

            d_signed = wp.length(point1_to_point2) - \
                       sphere_radius[batch_index, first_index] - \
                       sphere_radius[batch_index, second_index]
            d = wp.clamp(d_signed, min_depth, max_depth)

            # Project the FIRST sphere's velocity along the pair direction (the
            # pair formula; both sides share this gate). Positive dir_vel means
            # moving away from the paired sphere.
            dir_vel = -wp.dot(n, robot_body_point_vels[batch_index, first_index])

            # Signed distance is shared by both spheres of the pair.
            sd = wp.min(sd, d_signed)
            wsd = wp.min(wsd, d_signed)

            if d_signed <= engage_depth:
                switch = float(1.)
                if velocity_gate and d_signed > breakaway_depth:
                    switch = 0.5 * (wp.tanh(-velocity_gate_sharpness*(dir_vel - velocity_gate_offset)) + 1.)

                # This sphere's side of the pair direction.
                n_own = n
                if self_partner_is_first[k] == 0:
                    n_own = -n

                # Per-pair distance weight is 1/d³ — same rationale as env-collision.
                accel = accel + metric_scalar * (1./(d*d*d)) * n_own * switch
                metric = metric + wp.outer(n_own, n_own) * metric_scalar * (1./(d*d*d)) * switch

    signed_sphere_distance[batch_index, point_index] = sd
    weighted_signed_distance[batch_index, point_index] = wsd
    base_acceleration[batch_index, point_index] = accel
    for i in range(3):
        for j in range(3):
            metric_per_sphere[batch_index, point_index, i, j] = metric[i, j]


def build_self_collision_partner_csr(collision_matrix, device):
    """Per-sphere CSR of declared self-collision partners.

    ``collision_matrix`` is the (n, n) int table with exactly one nonzero per
    declared pair; its nonzero entries in row-major order are the declared
    pairs ``(first, second)`` in the order the pair kernel used to launch
    them. Each pair contributes one entry to ``first`` (``is_first=1``,
    partner ``second``) and one to ``second`` (``is_first=0``, partner
    ``first``); a sphere's entries are ordered by declared-pair index.

    :return: ``(offsets, indices, is_first, num_pairs)`` — int32 tensors on
             ``device`` of shapes ``(n + 1,)``, ``(2 * num_pairs,)``,
             ``(2 * num_pairs,)``; the two flat arrays are empty when no
             pair is declared.
    """
    num_points = collision_matrix.shape[0]
    pairs = collision_matrix.nonzero(as_tuple=False).to(device=device, dtype=torch.int64)
    num_pairs = pairs.shape[0]
    pair_ids = torch.arange(num_pairs, device=device, dtype=torch.int64)

    owners = torch.cat([pairs[:, 0], pairs[:, 1]])
    partners = torch.cat([pairs[:, 1], pairs[:, 0]])
    is_first = torch.cat([torch.ones_like(pair_ids), torch.zeros_like(pair_ids)])
    # Group by owner, declared-pair order within an owner (a single sort key
    # keeps the order deterministic without relying on a stable argsort).
    order = torch.argsort(owners * max(num_pairs, 1) + torch.cat([pair_ids, pair_ids]))

    counts = torch.bincount(owners, minlength=num_points)
    offsets = torch.zeros(num_points + 1, device=device, dtype=torch.int64)
    offsets[1:] = torch.cumsum(counts, dim=0)

    return (offsets.to(torch.int32).contiguous(),
            partners[order].to(torch.int32).contiguous(),
            is_first[order].to(torch.int32).contiguous(),
            num_pairs)


def eval_collision_response_func(point_positions, point_velocities, allocated_data):
    """
    Prepare buffers and launch the two collision-response kernels:
    env_collision_response then self_collision_response.

    :param point_positions: ``(B, num_body_points)`` warp vec3 array, sphere positions
    :param point_velocities: ``(B, num_body_points)`` warp vec3 array, sphere velocities
    :param allocated_data: dict of allocated buffers and parameters
    """

    batch_size = allocated_data['batch_size']
    num_points = allocated_data['num_points']
    num_meshes = allocated_data['object_mesh'].shape[1]
    num_self_pairs = allocated_data['num_self_pairs']

    # Reset output buffers.
    signed_sphere_distance = wp.torch.to_torch(allocated_data['signed_sphere_distance'])
    signed_sphere_distance.zero_().add_(1e6)
    allocated_data['signed_sphere_distance'] = wp.torch.from_torch(signed_sphere_distance)

    weighted_signed_distance = wp.torch.to_torch(allocated_data['weighted_signed_distance'])
    weighted_signed_distance.zero_().add_(1e6)
    allocated_data['weighted_signed_distance'] = wp.torch.from_torch(weighted_signed_distance)

    metric_per_sphere = wp.torch.to_torch(allocated_data['metric_per_sphere'])
    metric_per_sphere.zero_()
    allocated_data['metric_per_sphere'] = wp.torch.from_torch(metric_per_sphere)

    base_acceleration = wp.torch.to_torch(allocated_data['base_acceleration'])
    base_acceleration.zero_()
    allocated_data['base_acceleration'] = wp.torch.from_torch(base_acceleration, dtype=wp.vec3)

    cp_vel = wp.torch.to_torch(allocated_data['collision_point_velocity'])
    cp_vel.zero_()
    allocated_data['collision_point_velocity'] = wp.torch.from_torch(cp_vel, dtype=wp.vec3)

    # Env-collision: one thread per (batch, sphere), looping over the mesh
    # slots. Skip launch if no meshes (empty world): nothing to sum.
    if num_meshes > 0:
        wp.launch(kernel=env_collision_response,
                  dim=[batch_size, num_points],
                  inputs=[
                      point_positions,
                      point_velocities,
                      allocated_data['sphere_radius'],
                      allocated_data['object_mesh'],
                      allocated_data['object_indicator'],
                      allocated_data['object_transforms'],
                      allocated_data['object_velocities'],
                      num_meshes,
                      allocated_data['max_depth'],
                      allocated_data['min_depth'],
                      allocated_data['engage_depth'],
                      allocated_data['breakaway_depth'],
                      allocated_data['metric_scalar'],
                      allocated_data['velocity_gate'],
                      allocated_data['velocity_gate_sharpness'],
                      allocated_data['velocity_gate_offset'],
                      allocated_data['sphere_env_weights'],
                  ],
                  outputs=[
                      allocated_data['signed_sphere_distance'],
                      allocated_data['weighted_signed_distance'],
                      allocated_data['base_acceleration'],
                      allocated_data['metric_per_sphere'],
                      allocated_data['collision_point_velocity'],
                  ],
                  device=allocated_data['device'])

    # Self-collision: one thread per (batch, sphere), looping over the
    # sphere's declared partners. Skip launch if no pairs declared (robot
    # has no self-collision rules).
    if num_self_pairs > 0:
        wp.launch(kernel=self_collision_response,
                  dim=[batch_size, num_points],
                  inputs=[
                      point_positions,
                      point_velocities,
                      allocated_data['sphere_radius'],
                      allocated_data['self_partner_offsets'],
                      allocated_data['self_partner_indices'],
                      allocated_data['self_partner_is_first'],
                      allocated_data['min_depth'],
                      allocated_data['max_depth'],
                      allocated_data['engage_depth'],
                      allocated_data['breakaway_depth'],
                      allocated_data['metric_scalar'],
                      allocated_data['velocity_gate'],
                      allocated_data['velocity_gate_sharpness'],
                      allocated_data['velocity_gate_offset'],
                  ],
                  outputs=[
                      allocated_data['signed_sphere_distance'],
                      allocated_data['weighted_signed_distance'],
                      allocated_data['base_acceleration'],
                      allocated_data['metric_per_sphere'],
                  ],
                  device=allocated_data['device'])

# Define PyTorch autograd op to invoke collision response kernel, performing the
# forward and backward pass
class CollisionResponse(torch.autograd.Function):

    @staticmethod
    def forward(ctx, point_positions, point_velocities, allocated_data):
        """
        :param point_positions: b x (3 * num_body_points) Pytorch tensor of 3D body point positions
        :param point_velocities: b x (3 * num_body_points) Pytorch tensor of 3D body point
               velocities
        :param allocated_data: dict of various data structures for the collision response kernel
        """

        # Hold onto recording of kernel launches.
        ctx.tape = wp.Tape()

        # Hold onto inputs and outputs
        ctx.point_positions = wp.torch.from_torch(point_positions, dtype=wp.vec3)
        ctx.point_velocities = wp.torch.from_torch(point_velocities, dtype=wp.vec3)
        ctx.allocated_data = allocated_data

        with ctx.tape:
            eval_collision_response_func(
                ctx.point_positions,
                ctx.point_velocities,
                ctx.allocated_data)

        return (wp.torch.to_torch(ctx.allocated_data['signed_sphere_distance']),
                wp.torch.to_torch(ctx.allocated_data['weighted_signed_distance']),
                wp.torch.to_torch(ctx.allocated_data['base_acceleration']),
                wp.torch.to_torch(ctx.allocated_data['metric_per_sphere']),
                wp.torch.to_torch(ctx.allocated_data['collision_point_velocity']))

    @staticmethod
    def backward(ctx, adj_signed_sphere_distance, adj_weighted_signed_distance,
                 adj_base_acceleration, adj_metric, adj_collision_point_velocity):
        """
        :param adj_signed_sphere_distance: Pytorch tensor gradient of signed sphere distance
        :param adj_weighted_signed_distance: Pytorch tensor gradient of weighted signed distance
        :param adj_base_acceleration: Pytorch tensor gradient of base acceleration
        :param adj_metric: Pytorch tensor gradient of metric
        :return: Pytorch tensor gradients with respect to body point position and velocity
        """
        # Map incoming Torch grads to the output variable grads.
        # Ensure contiguous layout since PyTorch may pass broadcast (stride-0) grads.
        ctx.allocated_data['signed_sphere_distance'].grad = wp.torch.from_torch(adj_signed_sphere_distance.contiguous())
        ctx.allocated_data['weighted_signed_distance'].grad = wp.torch.from_torch(adj_weighted_signed_distance.contiguous())
        ctx.allocated_data['base_acceleration'].grad = wp.torch.from_torch(adj_base_acceleration.contiguous(), dtype=wp.vec3)
        ctx.allocated_data['metric_per_sphere'].grad = wp.torch.from_torch(adj_metric.contiguous())

        # Calculate gradients
        ctx.tape.backward()

        wp.synchronize_device()

        # Return adjoint w.r.t. inputs
        return (wp.torch.to_torch(ctx.tape.gradients[ctx.point_positions]),
                wp.torch.to_torch(ctx.tape.gradients[ctx.point_velocities]),
                None)

class BaseFabricRepulsion():
    """
    Calculates base metric, acceleration, and signed distance for every body sphere
    origin on the robot.
    """
    def __init__(self, params, batch_size, sphere_radius, collision_matrix, device):
        """
        Constructor.
        ------------------------------------------
        :param params: dict of collision parameters and body point frame data
        :param batch_size: int, size of batch
        :param sphere_radius: bxn Pytorch tensor, b is batch size, n is number of body spheres
        :param collision_matrix: nxn Pytorch tensor, n is number of body spheres
        """
        # Some signals to calculate and maintain
        self._num_points = sphere_radius.shape[1]
        self._base_metric = None
        self._accel_dir = None
        self._signed_distance = None
        self._weighted_signed_distance = None
        self._collision_point_velocity = None
        self._in_collision = None

        # Per-sphere repulsion weights (0=off, 1=full).
        # Controls environment repulsion only; self-collision pairs are independent.
        # Pre-allocated at fixed addresses for CUDA graph compatibility.
        self._sphere_weights = torch.ones(batch_size, self._num_points, device=device)

        # Precompute the per-sphere CSR of declared self-collision partners.
        # ``collision_matrix`` is the (n, n) int table set by GlobalFabric with
        # exactly one 1 per declared pair (no double-counting). The self
        # kernel launches one thread per sphere and indexes the CSR offsets
        # by sphere, so the matrix must be square over exactly these spheres;
        # a mismatch would be a silent out-of-bounds read in the kernel.
        # The torch tensors stay referenced here so the Warp views alias
        # live memory for the object's lifetime (CUDA-graph friendly).
        if (collision_matrix.dim() != 2
                or collision_matrix.shape[0] != collision_matrix.shape[1]
                or collision_matrix.shape[0] != self._num_points):
            raise ValueError(
                f"collision_matrix must be a square ({self._num_points}, {self._num_points}) "
                f"table over the spheres in sphere_radius; got shape "
                f"{tuple(collision_matrix.shape)} for {self._num_points} spheres")
        (self._self_partner_offsets_torch,
         self._self_partner_indices_torch,
         self._self_partner_is_first_torch,
         num_self_pairs) = build_self_collision_partner_csr(collision_matrix, device)
        if num_self_pairs == 0:
            self_partner_offsets_wp = None
            self_partner_indices_wp = None
            self_partner_is_first_wp = None
        else:
            self_partner_offsets_wp = wp.torch.from_torch(
                self._self_partner_offsets_torch, dtype=wp.int32)
            self_partner_indices_wp = wp.torch.from_torch(
                self._self_partner_indices_torch, dtype=wp.int32)
            self_partner_is_first_wp = wp.torch.from_torch(
                self._self_partner_is_first_torch, dtype=wp.int32)

        # Dictionary of various signals required for repulsion calculations.
        self.allocated_data =\
            { 'batch_size': batch_size,
              'num_points': self._num_points,
              'robot_body_points': wp.zeros(shape=(batch_size, self._num_points), dtype=wp.vec3, device=device),
              'robot_body_point_vels': wp.zeros(shape=(batch_size, self._num_points), dtype=wp.vec3, device=device),
              'sphere_radius': wp.torch.from_torch(sphere_radius),
              'object_mesh': None,
              'object_indicator': None,
              'object_transforms': None,
              'object_velocities': None,
              'max_depth': params['max_depth'],
              'min_depth': params['min_depth'],
              'engage_depth': params['engage_depth'],
              'breakaway_depth': params['breakaway_depth'],
              'metric_scalar': params['metric_scalar'],
              'velocity_gate': params['velocity_gate'],
              'velocity_gate_sharpness': params['velocity_gate_sharpness'],
              'velocity_gate_offset': params['velocity_gate_offset'],
              'self_partner_offsets': self_partner_offsets_wp,
              'self_partner_indices': self_partner_indices_wp,
              'self_partner_is_first': self_partner_is_first_wp,
              'num_self_pairs': num_self_pairs,
              'sphere_env_weights': wp.torch.from_torch(self._sphere_weights),
              'signed_sphere_distance': wp.zeros(shape=(batch_size, self._num_points), dtype=float, device=device),
              'weighted_signed_distance': wp.zeros(shape=(batch_size, self._num_points), dtype=float, device=device),
              'base_acceleration': wp.zeros(shape=(batch_size, self._num_points), dtype=wp.vec3, device=device),
              # Per-sphere 3x3 metric blocks — replaces the legacy dense
              # (B, 3n, 3n) tensor whose ~99% of entries were always zero.
              'metric_per_sphere': wp.zeros(shape=(batch_size, self._num_points, 3, 3), dtype=float, device=device),
              'collision_point_velocity': wp.zeros(shape=(batch_size, self._num_points), dtype=wp.vec3, device=device),
              'device': device }

    def calculate_response(self, x, xd, object_mesh_ids, object_indicator,
                           object_transforms, object_velocities):
        """
        Invokes the collision reponse kernel and calculates base metric response, acceleration
        direction, and collision status.
        ------------------------------------------
        :param x: bx(3*n) Pytorch tensor that the 3D location of every body sphere origin stacked
        :param xd: bx(3*n) Pytorch tensor that the 3D velocity of every body sphere origin stacked
        :param object_mesh_ids: 2D int Warp array referencing object meshes
        :param object_indicator: 2D Warp array of type uint64, indicating the presence
                                 of a Warp mesh in object_ids at corresponding index
                                 0=no mesh, 1=mesh
        :param object_transforms: warp array (batch, max_objects, 7) float, per-mesh rigid
                                  transforms (body-local → robot frame). Required — pass
                                  ``world.get_mesh_transforms()`` so YAML / bridge-driven
                                  poses are honored. Previously defaulted to identity
                                  silently, which caused virtual walls to collapse to
                                  origin whenever the caller forgot the kwarg.
        :param object_velocities: warp array (batch, max_objects, 6) float, per-mesh
                                  linear + angular velocity. Required — pass
                                  ``world.get_mesh_velocities()``.
        """
        if object_transforms is None:
            raise ValueError(
                "object_transforms is required. Pass `world.get_mesh_transforms()` "
                "from your WorldMeshesModel — the per-slot poses (YAML-declared + any "
                "bridge-driven updates) live there. The identity-transform fallback was "
                "removed because it silently ignored world poses.")
        if object_velocities is None:
            raise ValueError(
                "object_velocities is required. Pass `world.get_mesh_velocities()` "
                "from your WorldMeshesModel (zeros by default; populated by "
                "`world.update_velocities()` or bridge writes).")

        batch_size = self.allocated_data['batch_size']
        num_points = self.allocated_data['num_points']
        self.allocated_data['object_mesh'] = object_mesh_ids
        self.allocated_data['object_indicator'] = object_indicator
        self.allocated_data['object_transforms'] = object_transforms
        self.allocated_data['object_velocities'] = object_velocities
        # Sync sphere env weights into warp array for the kernel (clamped to [0, 1])
        self.allocated_data['sphere_env_weights'] = wp.torch.from_torch(
            self._sphere_weights.clamp(0.0, 1.0))
        # Launch the collision response kernel
        (signed_distance, weighted_signed_distance, base_acceleration, metric,
         collision_point_vel) = \
            CollisionResponse.apply(x.reshape(batch_size, num_points, 3),
                                    xd.reshape(batch_size, num_points, 3),
                                    self.allocated_data)
        if self._signed_distance is None:
            self._signed_distance = signed_distance
            self._weighted_signed_distance = weighted_signed_distance
            self._collision_point_velocity = collision_point_vel
        else:
            self._signed_distance.copy_(signed_distance)
            self._weighted_signed_distance.copy_(weighted_signed_distance)
            self._collision_point_velocity.copy_(collision_point_vel)

        # Store raw (unnormalized) metric and acceleration direction.
        # Per-sphere normalization is handled by RootSpaceBodySphereRepulsion.
        if self._base_metric is None:
            self._base_metric = metric
        else:
            self._base_metric.copy_(metric)

        if self._accel_dir is None:
            self._accel_dir = torch.nn.functional.normalize(base_acceleration, dim=-1)
        else:
            self._accel_dir.copy_(torch.nn.functional.normalize(base_acceleration, dim=-1))

        # Report collision detection. True if any negative distance is found across the entire
        # robot body
        _in_collision, _ = (self._signed_distance < 0.).max(dim=-1)
        if self._in_collision is None:
            self._in_collision = _in_collision
        else:
            self._in_collision.copy_(_in_collision)

    @property
    def collision_status(self):
        return self._in_collision

    @property
    def base_metric(self):
        return self._base_metric

    @property
    def accel_dir(self):
        return self._accel_dir

    @property
    def collision_point_velocity(self):
        """Per-sphere collision point velocity (batch, n, 3) in world frame."""
        return self._collision_point_velocity

    @property
    def signed_distance(self):
        return self._signed_distance

    @property
    def weighted_signed_distance(self):
        return self._weighted_signed_distance

    @property
    def sphere_weights(self):
        """Per-sphere repulsion weights (batch, num_spheres). 0=off, 1=full.
        Controls environment (mesh) repulsion only; self-collision is unaffected.
        Modify in-place to control repulsion strength per sphere."""
        return self._sphere_weights

    @property
    def num_points(self):
        return self._num_points


class RootSpaceBodySphereRepulsion(BaseFabricTerm):
    """
    Body sphere repulsion that computes per-sphere pullback to root (joint) space.
    Each sphere's metric is normalized independently, then pulled back through its
    Jacobian rows and summed. This eliminates cross-sphere normalization dilution.
    A max_mass_per_link cap ensures sphere count invariance per link.

    Lives on the identity taskmap so eval_container passes through root-space
    metric and force unchanged.
    """
    def __init__(self, is_forcing_policy, params, batch_size, num_joints,
                 num_points, sphere_radii, device, graph_capturable):
        """
        :param is_forcing_policy: bool
        :param params: dict of collision parameters
        :param batch_size: int
        :param num_joints: int, root space dimensionality
        :param num_points: int, number of collision spheres
        :param sphere_radii: list or 1D tensor of per-sphere radii (length num_points)
        :param device: str
        :param graph_capturable: bool
        """
        super().__init__(is_forcing_policy, params, device, graph_capturable=graph_capturable)
        self.batch_size = batch_size
        self.num_joints = num_joints
        self.num_points = num_points

        # L2-normalized radii for budget weighting: r_i / ||r||_2
        # For uniform spheres this recovers 1/√N exactly.
        self._radius_weights = torch.zeros(num_points, dtype=torch.float32, device=device)
        self.set_sphere_radii(sphere_radii)

        # Pre-allocate root-space outputs (lazy init)
        self._root_metric = None
        self._root_force = None
        # Cache for the normalized + budget-scaled per-sphere metric blocks.
        # metric_eval computes it; force_eval reuses it (eval_fabrics always
        # calls metric_eval then force_eval consecutively, with identical
        # inputs to _normalize_and_scale_blocks). Saves one normalize cycle
        # per RootSpaceBodySphereRepulsion instance per step.
        self._blocks_scaled = None  # (batch, n, 3, 3)

    def set_sphere_radii(self, sphere_radii):
        """Refresh the per-sphere budget weights from new radii [m], in place.

        The weights are r_i / ||r||_2, so every sphere's share of the repulsion budget depends on
        every radius: one radius changed at runtime (GlobalFabric.set_sphere_radius) refreshes
        them all. A sphere at radius 0 gets weight 0, which is what removes a disabled sphere's
        force and metric from the root-space terms. Every radius at 0 is a legal state and
        leaves every weight 0.
        """
        r = torch.as_tensor(sphere_radii, dtype=torch.float32, device=self.device)
        # The floor turns the 0 / 0 of all-zero radii into zero weights. Writing into the
        # existing buffer keeps a captured CUDA graph reading the updated values.
        norm = torch.sqrt((r**2).sum()).clamp_min(torch.finfo(torch.float32).tiny)
        self._radius_weights.copy_(r / norm)

    def _normalized_blocks(self, blocks):
        """Per-sphere Frobenius-normalized blocks. Identical for both policies
        (they differ only in the distance scaling)."""
        eps = 1e-6
        per_sphere_norms = torch.sqrt((blocks ** 2).sum(dim=(2, 3)) + eps * eps)
        inv_norms = 1.0 / per_sphere_norms
        return blocks * inv_norms.unsqueeze(2).unsqueeze(3)

    def _dist_scale(self, repulsion, is_forcing_policy):
        """Per-sphere budget-allocated distance scaling (batch, n): the budget is
        spread over spheres by 1/dist² and capped at the policy's budget ceiling.
        Takes is_forcing_policy as an arg so the forcing term can also evaluate
        the geometric scaling when forming the combined metric (see metric_eval)."""
        eps = 1e-6
        unsigned_dist = torch.clamp(repulsion.weighted_signed_distance, min=self.params['rescaled_min_dist'])
        if is_forcing_policy:
            metric_scalar = self.params['forcing_metric_scalar']
            budget = self.params['forcing_metric_budget']
        else:
            metric_scalar = self.params['geom_metric_scalar']
            budget = self.params['geom_metric_budget']

        # L2-normalized radii (= 1/√N for uniform spheres; larger spheres weighted more).
        w = metric_scalar * self._radius_weights.unsqueeze(0) / (unsigned_dist ** 2 + eps)  # (batch, n)
        w_sum = w.sum(dim=1, keepdim=True)              # (batch, 1)
        budget_used = torch.clamp(w_sum, max=budget)
        return budget_used * w / (w_sum + eps)  # (batch, n)

    def _normalize_and_scale_blocks(self, blocks, repulsion):
        """This policy's scaled per-sphere blocks: normalized · own dist scale."""
        scale = self._dist_scale(repulsion, self.is_forcing_policy)
        return self._normalized_blocks(blocks) * scale.unsqueeze(2).unsqueeze(3)

    def _init_buffers(self, batch_size):
        """Lazy init of pre-allocated buffers."""
        nj = self.num_joints
        dev = self.device
        self._root_metric = torch.zeros(batch_size, nj, nj, device=dev)
        self._root_force = torch.zeros(batch_size, nj, device=dev)

    def metric_eval(self, x, xd, features):
        """
        Compute root-space metric via per-sphere pullback.
        :param x: bxN joint positions (identity taskmap)
        :param xd: bxN joint velocities
        :param features: dict with 'base_repulsion' and 'jac'
        """
        if self._root_metric is None:
            self._init_buffers(x.shape[0])
            self.metric = self._root_metric
            self.force = self._root_force

        if self.graph_capturable:
            self._root_metric.zero_().detach_()
            self._root_force.zero_().detach_()
        else:
            self._root_metric = torch.zeros_like(self._root_metric)
            self._root_force = torch.zeros_like(self._root_force)
            self.metric = self._root_metric
            self.force = self._root_force

        if features is None:
            return

        repulsion = features['base_repulsion']
        jac = features['jac']  # (batch, 3n, num_joints)
        n = self.num_points
        nj = self.num_joints
        bs = x.shape[0]

        # base_metric is (B, n, 3, 3) from the kernel. Normalize once; cache this
        # policy's own scaled blocks for force_eval.
        blocks_normalized = self._normalized_blocks(repulsion.base_metric)
        scale_self = self._dist_scale(repulsion, self.is_forcing_policy)
        self._blocks_scaled = blocks_normalized * scale_self.unsqueeze(2).unsqueeze(3)

        # M_leaf needs Jᵀ(M_forcing + M_geom)J. Both policies share the normalized
        # blocks and differ only by a per-sphere scalar, so M_f + M_g =
        # blocks·(s_f + s_g) — one pullback covers both. The forcing term carries
        # it; the geometric term contributes no metric. (Forces stay separate.)
        if not self.is_forcing_policy:
            return

        scale_other = self._dist_scale(repulsion, not self.is_forcing_policy)
        M_combined = blocks_normalized * (scale_self + scale_other).unsqueeze(2).unsqueeze(3)

        # Pullback Σᵢ JᵢᵀMᵢJᵢ as ONE large batched GEMM: M is block-diagonal
        # over spheres, so the sum equals J_bigᵀ @ (M·J)_big with J_big = jac
        # (bs, 3n, nj). MJ stays per-sphere (tiny); the expensive contraction
        # becomes (bs, nj, 3n) @ (bs, 3n, nj) — replacing bs·n micro-GEMMs, a
        # (bs, n, nj, nj) intermediate (~570 MiB at bs=4096), and a separate
        # reduction.
        M_flat = M_combined.reshape(bs * n, 3, 3)
        J_flat = jac.reshape(bs * n, 3, nj)
        MJ_big = torch.bmm(M_flat, J_flat).reshape(bs, n * 3, nj)
        root = torch.bmm(jac.transpose(1, 2), MJ_big)

        if self.graph_capturable:
            self._root_metric.copy_(root)
        else:
            self._root_metric = root
            self.metric = self._root_metric

    def force_eval(self, x, xd, features):
        """
        Compute root-space force via per-sphere pullback.
        """
        if features is None:
            return

        repulsion = features['base_repulsion']
        jac = features['jac']
        n = self.num_points
        bs = x.shape[0]

        # Per-sphere acceleration direction, sphere velocity, and relative velocity
        accel_dir = repulsion.accel_dir  # (batch, n, 3)
        sphere_vel = torch.bmm(jac, xd.unsqueeze(2)).squeeze(2).reshape(bs, n, 3)

        # Collision point velocity from kernel (batch, n, 3)
        cp_vel = repulsion.collision_point_velocity  # None for static-only
        if cp_vel is None:
            cp_vel = torch.zeros_like(sphere_vel)

        # Relative closing velocity of sphere toward collision point.
        # Used for damping: opposes relative approach.
        closing_vel = sphere_vel - cp_vel

        # Relative velocity magnitude for geometric scaling.
        # |cp_vel - sphere_vel|² — catches wall motion even when robot is stationary.
        rel_vel = cp_vel - sphere_vel
        vel_squared = (rel_vel ** 2).sum(dim=2, keepdim=True)

        if self.is_forcing_policy:
            xdd = -self.params['constant_accel'] * accel_dir - \
                  self.params['damping_gain'] * closing_vel
        else:
            xdd_not_hd2 = -self.params['constant_accel_geom'] * accel_dir
            xdd = vel_squared * xdd_not_hd2

        # Reuse the blocks_scaled cached by metric_eval (called immediately
        # before this in BaseFabricTerm.forward). Falls back to recomputing if
        # force_eval is somehow invoked without a prior metric_eval — shouldn't
        # happen in eval_fabrics flow but keeps the code self-contained.
        if self._blocks_scaled is None:
            blocks_scaled = self._normalize_and_scale_blocks(repulsion.base_metric, repulsion)
        else:
            blocks_scaled = self._blocks_scaled

        # Per-sphere leaf force M_i @ xdd_i as multiply+reduce — a (bs·n, 3, 1)
        # bmm is a pathological cuBLAS shape, ~10x slower than these two
        # elementwise kernels. Pullback Σᵢ Jᵢᵀ f_i stays ONE batched GEMV.
        leaf_force = (blocks_scaled * xdd.unsqueeze(2)).sum(-1).reshape(bs, n * 3, 1)
        root_force = torch.bmm(jac.transpose(1, 2), leaf_force).squeeze(2)

        if self.graph_capturable:
            self._root_force.copy_(-root_force)
        else:
            self._root_force = -root_force
            self.force = self._root_force
