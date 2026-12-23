<div id="robots-and-worlds"></div>

# Robots and worlds

A `GlobalFabric` is built from a **robot configuration**: a YAML file in
[`src/fabrics_sim/robot_configs/`](../../src/fabrics_sim/robot_configs) that names the
robot's asset tree, its USD, its fabric parameters, its default configuration
and its body parts. Five configurations ship with this release.

## Packaged configurations

| `--robot` | Robot | Body parts | Public joints | Asset tree | World |
| --- | --- | --- | --- | --- | --- |
| `franka` | Franka Panda arm and its two-finger gripper | `right_arm` (arm), `right_hand` (hand) | 9 | `franka` | `franka_boxes`: a table |
| `droid` | Franka Panda arm with an articulated Robotiq 2F-85 gripper, the DROID reference platform | `right_arm` (arm), `gripper` (hand) | 8 | `droid` | `droid_boxes`: a table and two walls |
| `droid_fr3` | The Droid built on a Franka FR3 arm, with the joint limits its controller enforces | `right_arm` (arm), `gripper` (hand) | 8 | `droid` | `droid_fr3_boxes`: a table and two walls |
| `kuka_allegro` | KUKA LBR iiwa 7 arm with an Allegro hand | `right_arm` (arm), `right_hand` (hand) | 23 | `kuka_allegro` | `kuka_allegro_boxes`: a table, walls, a floor and a box named `camera2` |
| `rizon4s_sharpa` | Flexiv Rizon 4s arm with a Sharpa Wave hand | `right_arm` (arm), `right_hand` (hand) | 29 | `rizon4s_sharpa` | `rizon4s_sharpa_boxes`: a table, walls and a floor |

World names identify available world files;
pass the desired world explicitly when constructing `WorldMeshesModel`.

`droid` and `droid_fr3` are two configurations of one asset tree. The Robotiq
gripper has one public joint; its five mimic joints follow it through the
fabric's mimic kinematics and do not appear in `q`.

Each configuration names its fabric parameters in
[`src/fabrics_sim/fabric_params/`](../../src/fabrics_sim/fabric_params): attractor
gains, joint-limit barriers, collision rules and speed limits. `droid_fr3`
layers its parameters over the Droid's.

## What a configuration declares

The Franka configuration shows the shape:

```{literalinclude} ../../src/fabrics_sim/robot_configs/franka.yaml
:language: yaml
:lines: 4-
```

- `asset_tree` names the pinned [asset tree](asset-trees.md) the robot's files
  come from; `robot_dir_name` and `robot_name` select the USD inside it.
- `kinematics_source: "usd"` reads the joint topology, limits, task frames,
  mimic joints and inertials from the composed USD. Configurations must declare
  it.
- `body_parts` lists each part's joints and type. An `arm` part gets a palm pose
  attractor on its `palm_control_point_frames`
  ([palm control frames](palm-control-frames.md)); every part gets joint-space
  attractors.
- `default_config_rad` is the starting configuration; `fabric.default_config`
  returns it batched.

The collision spheres' frames and radii come from the composed USD only; a YAML
override of them is refused. See [collision spheres](collision-spheres.md).

## Worlds

A world file in [`src/fabrics_sim/worlds/`](../../src/fabrics_sim/worlds) lists
objects by name:

```yaml
table:
  env_index: all
  type: box
  scaling: 0.725 1.16 0.03
  transform: -0.5725 0.088 0.235 0. 0. 0. 1.
```

`type` names a collision mesh in the `meshes.yaml` manifest of the pinned
`fabrics_objects` tree (`box`, `cylinder` and `sphere`); `scaling` scales it per
axis and `transform` places it as position and quaternion
(`x y z qx qy qz qw`). `env_index` selects the environments that hold the
object. Load a world by its name without `.yaml`:

```python
world = WorldMeshesModel(batch_size, max_objects_per_env=20, device=device,
                         world_filename="franka_boxes")
```

With neither `world_filename` nor `world_dict` the world is empty. To use your
own geometry, register it with the world's `GeometryRegistry`:
`register_from_trimesh` takes vertices and faces, `register_from_usd` a USD mesh
prim, and `register_object_type` a type from the manifest. Each registration owns
its scaled BVH. `IsaacLabObjectBridge` in `src/fabrics_sim/integration/isaac_lab.py`
writes Isaac Lab object state into a `WorldMeshesModel`, including a nearest-K
selection of objects into slots reserved with `num_dynamic_slots`.
