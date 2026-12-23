<div id="collision-spheres"></div>

# Collision spheres

A fabric avoids the world and the robot's own links with a set of spheres
attached to the robot's links. [`scripts/generate_collision_spheres.py`](../../scripts/generate_collision_spheres.py)
places them with CMA-ES optimization on each link's collision mesh. Run it on a
[working copy](asset-trees.md#working-copies-for-asset-regeneration) of the
robot's tree.

## Generate spheres for a new robot

**1. Generate a configuration from the URDF.**

```bash
python scripts/generate_collision_spheres.py init \
    --models-dir "$MODELS_DIR" \
    --urdf "$MODELS_DIR/urdf/robot/robot.urdf" \
    --output_config path/to/sphere_gen_config.yaml
```

This discovers every link with a collision mesh, classifies the links into
groups (arm, palm, finger phalanges, knuckles, fingertips and so on) and computes
per-link padding proportional to each link's bounding-box diagonal. Larger links
get more padding, a bigger safety margin; smaller links get less.

**2. Review and adjust the configuration.** You may want to:

- adjust `padding_fraction` per group, which controls how far spheres extend
  beyond the mesh;
- adjust `min_spheres` and `max_spheres` per group;
- remove groups you do not need, for example `base` or `bracket`;
- add `xacro` entries if your robot compiles its URDF from xacro;
- add `collision_spheres_usd` to update the ordered USD sphere authoring source;
- replace a link's `mesh` with `spheres: [{center: [x, y, z], radius: r}, ...]`
  (link frame, metres) to keep hand-authored spheres that no fit reproduces;
  generation writes them unchanged.

A configuration with authored spheres requires `source_urdf`, relative to
`$MODELS_DIR`, naming the robot URDF without generated sphere links. `init`
records this path; for an older configuration, add it before adding authored
spheres. Before fitting or writing outputs, generation refuses an `output_urdf`
that is the `source_urdf` file, unknown authored parent links, and generated
link or joint names already present in that URDF (for a fitted link, every name
up to its group's `max_spheres`).

Example additions, with paths relative to `$MODELS_DIR`:

```yaml
source_urdf: urdf/robot/robot.urdf
xacro:
  - input: urdf/robot/robot_spheres.urdf.xacro
    output: urdf/robot/robot_spheres.urdf
collision_spheres_usd: collision_spheres/robot.usda
```

**3. Run sphere generation.**

```bash
python scripts/generate_collision_spheres.py generate path/to/sphere_gen_config.yaml --models-dir "$MODELS_DIR"
```

This runs CMA-ES on each link's convex hull, each in a separate subprocess for
memory safety, prunes mostly contained spheres, and then:

1. writes the collision-sphere URDF;
2. writes the ordered sphere set and radii to `collision_spheres_usd`, if
   configured;
3. compiles the xacro files, if configured.

Use `--dry_run` to preview without writing files, `--groups arm palm` to run
only some groups and `--no_xacro` to skip xacro compilation.

## From spheres to the fabric

[`scripts/build_fabrics_delta.py`](../../scripts/build_fabrics_delta.py) reads the
authoring layers in `$MODELS_DIR/collision_spheres/` and bakes their ordered
sets into each robot's composed fabric USD (see [Robot USD assets](robot-assets.md)).
The `fabrics:collisionSpheres` relationship targets the actual `UsdGeom.Sphere`
prims; `fabrics:collisionFrame` names their forward-kinematics frames and
`radius` supplies the controller radius. Visibility does not change the set.

For USD-backed `GlobalFabric` configurations, sphere frames and radii come only
from the composed USD; YAML overrides of these fields are refused. The fabric
parameters keep the collision-pair rules and gains. The runtime
`fabric_params` sphere fields stay populated for callers, as derived data.

## Discover self-collision pairs

The `collision_pairs` subcommand requires URDF link topology. All packaged
robot configurations use USD kinematics, and the subcommand passes their USD
path to a URDF XML parser. It therefore cannot run with any packaged
configuration; automatic discovery is unavailable for these robots. Edit the
format already used in the fabric parameters' `body_repulsion` block:
`collision_rules`, or `collision_link_prefix_pairs` for Franka, Droid (including
Droid FR3) and KUKA–Allegro. When both rule formats are present, `collision_rules`
takes precedence and the prefix pairs are ignored. An explicit nonempty
`collision_sphere_pairs` list overrides both rule formats.

## Per-body-part avoidance

```python
GlobalFabric(..., collision_avoidance={"right_hand": False})
```

excludes those body parts from both world avoidance and every incident
self-collision pair. Omitted parts stay enabled; unknown part names and
non-boolean values raise at construction. Use the robot's declared
[body-part names](robots.md#packaged-configurations).

The selection is made when the fabric is built: it prunes sphere kinematics and
pair buffers before CUDA capture, and changing it requires building the fabric
again. Disabling all parts omits the collision task map and repulsion terms
entirely. Joint limits, attractors, physical contacts and rendered USD geometry
are unchanged. Sphere names and radii still come from the USD;
`collision_sphere_frames` and `get_sphere_radii()` report the retained subset.
`get_collision_debug_state()` returns empty tensors when all parts are disabled.
`collision_status` keeps one flag per environment, all false in that case, so
reductions such as `collision_status.max()` stay valid. Per-sphere
`sphere_repulsion_weights` passed to `set_features` affect world avoidance only
and do not disable self-collision pairs.

## How the fit works

- Each link's collision mesh is loaded, converted to its convex hull and
  voxelized.
- CMA-ES optimizes sphere positions and radii to maximize interior volume
  coverage while respecting a padded mesh boundary.
- Padding scales with link size: `padding = padding_fraction × bounding_box_diagonal`.
- Spheres mostly contained in a larger sibling are pruned, controlled by
  `prune_overlap_ratio`.
- Each link runs in a separate Python subprocess to avoid memory accumulation.

## Group classification defaults

| Group | Link name pattern (case-insensitive, first match wins) | Spheres | Padding fraction |
| --- | --- | --- | --- |
| base | `^base_link$`, `_link_0$` | 1 | 0.10 |
| arm | `^link[0-9]+$`, `_link_[0-9]+$` | 2 | 0.17 |
| palm | `palm`, `hand.*MC$`, `hand.*base` | 1 | 0.30 |
| finger_mcp | `MCP` | 1 | 0.12 |
| finger_mc | `(thumb\|pinky\|little).*MC`, not followed by `P` | 2–5 | 0.04 |
| finger_pp | `_PP$`, `proximal` | 1–3 | 0.08 |
| finger_mp | `_MP$`, `medial` | 1–2 | 0.09 |
| finger_dp | `_DP$`, `distal` | 1–2 | 0.09 |
| fingertip | `elastomer`, `fingertip`, `tip$`, `biotac` | 1 | 0.12 |
| bracket | `bracket`, `mount`, `flange`, `coupler` | 1 | 0.10 |
| head | `head`, `neck`, `camera` | 1–2 | 0.15 |
| torso | `torso`, `chest`, `trunk`, `body` | 2–4 | 0.15 |
| leg | `leg`, `thigh`, `shank`, `shin`, `knee`, `hip`, `ankle` | 2 | 0.17 |
| foot | `foot`, `toe`, `sole` | 1–2 | 0.15 |

`init` fills these defaults in; override them in the configuration.
