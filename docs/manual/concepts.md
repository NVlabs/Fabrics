<div id="how-a-fabric-works"></div>

# How a fabric works

A geometric fabric is a second-order controller. At every step it takes the
robot's joint position $q$ and velocity $\dot q$ and returns a joint
acceleration $\ddot q$. That acceleration is the sum of simple behaviours,
each written in the space where it is easiest to state: an attractor in the
space of the palm's control points, a barrier in the space of distances to a
joint limit, a repulsion in the space of collision-sphere distances. Fabrics are
nonlinear, autonomous second-order differential equations designed to be
provably stable; this library evaluates them for a whole batch of robots at once
with NVIDIA Warp kernels and PyTorch tensors.

## The pieces

```{figure} assets/fabric-pipeline.svg
:alt: Task maps take joint position and velocity into task spaces; fabric terms and energies there produce metrics and forces; these are pulled back and summed into joint space, and the integrator advances the state.
:figclass: dex-diagram

One fabric step: map, evaluate, pull back, integrate.
```

**Task maps** (`src/fabrics_sim/taskmaps/`) take the joint state into a task
space and provide the Jacobian of that map:

| Task map | Space |
| --- | --- |
| `IdentityMap`, `SliceMap` | All joints, or a selection of them |
| `UpperJointLimitMap`, `LowerJointLimitMap` | Distance of each joint to its limits |
| `RobotFrameOriginsTaskMap` | Positions of named robot frames, such as palm control points and collision-sphere centres, from batched forward kinematics |
| `PointToLineTaskMap` | Distance of a frame to a line, for declared constraints |

**Fabric terms** (`src/fabrics_sim/fabric_terms/`) act in one task space. Each
returns a metric, the weight it carries, and a force:

| Term | Behaviour |
| --- | --- |
| `Attractor` | Pulls the mapped point toward a target: joint targets or palm control points |
| `SpringAttractor` | Spring-like attractor used by declared constraints |
| `JointLimitRepulsion` | Pushes joints away from their limits |
| `RootSpaceBodySphereRepulsion` | Pushes collision spheres away from world objects and from each other |

Terms come in two kinds. **Geometric** terms shape the paths the robot takes
without driving it anywhere; **forcing** terms push it, toward a target or away
from a limit. `GlobalFabric` builds a geometric and a forcing joint-space
attractor for each body part; its action modes weight the attractors with toggle
tensors, while joint limits and collision avoidance act in every mode.

**Energies** (`src/fabrics_sim/energy/`) measure the motion in a task space. A
`GlobalFabric` adds a Euclidean energy on the non-hand joints and one on the
palm origins. Hand joints are left out of the joint-space energy so that the
speed control does not regulate the fingers.

**The base fabric** (`BaseFabric`, a `torch.nn.Module` in
`src/fabrics_sim/fabrics/fabric.py`) holds one container per task map with its
terms and energies. Its forward pass evaluates every container, pulls the
metrics and forces back to joint space through the task maps' Jacobians and
sums them into a joint-space metric $M$ and force $f$.

**The integrator** turns them into the next state. `DisplacementIntegrator`
(`src/fabrics_sim/integrator/integrators.py`) computes
$\ddot q = -M^{-1} f$ and advances

$$
q_{t+1} = q_t + \Delta t\,\dot q_t + \tfrac12 \Delta t^2\,\ddot q, \qquad
\dot q_{t+1} = \dot q_t + \Delta t\,\ddot q.
$$

`ExplicitEulerIntegrator` and `SymplecticEulerIntegrator` are the alternatives.

## `GlobalFabric`: one controller per robot configuration

`GlobalFabric` (`src/fabrics_sim/fabrics/global_fabric.py`) builds a complete
fabric from a robot configuration YAML and its fabric parameters. For every
robot it adds, in order:

1. a joint-limit repulsion on all joints;
2. for each **arm**: a geometric joint-space attractor, a palm-pose attractor on
   the palm control points and a forcing joint-space attractor;
3. for each other **body part** (hand, gripper and so on): a geometric and a
   forcing joint-space attractor;
4. the joint-space energy on non-hand joints and the palm-origin energy;
5. the collision-sphere repulsion against the world and between declared body
   pairs;
6. any constraints the configuration declares.

Its constructor takes the configuration file name, the batch size, the device
and the timestep:

```python
GlobalFabric(
    robot_config_filename, batch_size, device, timestep,
    graph_capturable=True, inverse_impl="ldu",
    robot_config_overrides=None, fabric_param_overrides=None,
    *, include_collisions=True, cspace_only=False, collision_avoidance=None,
)
```

- `robot_config_overrides` and `fabric_param_overrides` replace configuration
  values before the fabric is built. A dictionary value merges into the fabric
  parameter block of the same key.
- `cspace_only=True` omits the palm task maps for callers that only send joint
  targets. Collision avoidance and joint limits remain.
- `collision_avoidance` switches collision avoidance per body part when the
  fabric is built. See [per-body-part avoidance](collision-spheres.md#per-body-part-avoidance).

[Run your first fabric](quickstart.md) shows the call sequence:
`set_action_mode`, then `set_features` and an integrator step per control step.

## Batches and CUDA graphs

Every tensor carries the batch as its first dimension, and the Warp kernels
evaluate all environments of the batch in one launch. On a GPU, build the fabric
with `graph_capturable=True` (the default) and capture one fabric evaluation and
integration step into a CUDA graph with `fabrics_sim.utils.utils.capture_fabric`.
Replaying the graph runs the whole step without Python overhead. Targets, the
action mode and the world's object poses are written into fixed buffers between
replays, so changing them does not require a new capture.

## World and collisions

The robot's collision model is a set of spheres attached to its links; their
frames and radii come from the robot's USD. The world is a
`WorldMeshesModel` (`src/fabrics_sim/worlds/world_mesh_model.py`): a fixed
number of object slots per environment, each holding a mesh with its pose and
velocity. Pass `world.get_object_ids()` to `set_features` every step; move
objects with `set_transform` or `set_transforms_tensor`. Self-collision pairs
come from the collision rules in the robot's fabric parameters. See
[Robots and worlds](robots.md) for the packaged worlds and how to register your
own object geometry.

## Speed control

Attractors can carry a velocity cap. `set_speed_scale` derates the caps of named
task maps, uniformly or per environment, and `rescale_velocity_max(decimation)`
divides every cap by the integration decimation when the fabric's velocity is
sent to a downstream PD controller several sub-steps at a time. The
`energy_target` argument of `set_features` sets the kinetic-energy ceiling the
speed-control damping uses, when the fabric parameters enable it.
