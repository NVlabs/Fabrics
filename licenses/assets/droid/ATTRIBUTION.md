# Droid (Franka Panda and Robotiq 2F-85): sources and modifications

This robot tree combines a Franka Emika Panda arm with a Robotiq 2F-85 gripper.
`LICENSE` reproduces the Panda Apache-2.0 and Robotiq BSD-3-Clause terms; the
franka_ros `NOTICE` travels in `NOTICE`. The converted, rotated and simplified
Panda meshes remain under Apache-2.0. Robotiq-derived meshes remain under
BSD-3-Clause. NVIDIA-authored additions are under the NVIDIA licence reproduced
in the last section of this tree's `LICENSE`.

Paths below are relative to `urdf/droid/` in this tree, except the tree-relative
`USD/` and `collision_spheres/` paths. The robot's USD assets
`USD/droid_sim/` and sphere set `collision_spheres/droid.usda` derive
from this tree. The Apache-2.0 licence covers only material from the covered Panda
files.

## Upstream sources

| Part | Source | Revision | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| Franka Emika Panda arm and hand: visual meshes, joint origins and arm joint limits | <https://github.com/frankaemika/franka_ros>, `franka_description/meshes/visual/` and `franka_description/robots/panda_arm.xacro` | `4d8d39f770083f3b4eb534787eb12e5fe3ab69f5` (meshes unchanged from `9fcc3f5`, 2019-10-14, through `ddd2fff`, 2025-10-24) | Franka Emika GmbH | Apache-2.0 |
| Robotiq 2F-85 gripper meshes, including the merged housing and simplified collision fingers | [Isaac Sim Robotiq 2F-85](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_robots_manipulator.html#robotiq), `Isaac/Robots/Robotiq/2F-85/parts/Defeatured_2F_85_PAD_OPEN_*step_*.usd` in the [Isaac Sim 5.1 asset pack](https://omniverse-content-production.s3.us-west-2.amazonaws.com/?list-type=2&prefix=Assets/Isaac/5.1/Isaac/Robots/Robotiq/2F-85/parts/) | Isaac Sim 5.1; the six parts and their SHA256 are listed below | Robotiq | BSD-3-Clause; [PickNik licence reference](https://github.com/PickNikRobotics/ros2_robotiq_gripper/blob/a5e1405098166dd9bd63fd24b3c03173fc1cb984/LICENSE), reproduced in this tree's `LICENSE` |

Files covered:

- Converted from the upstream COLLADA meshes to STL with the same geometry: the same set of
  triangles, each vertex within 1e-6 m of its upstream vertex (checked 2026-11-26 by merging
  coincident vertices at 1e-6 m, mapping every STL vertex to an upstream vertex and comparing
  the two triangle multisets):
  `meshes/panda_link0.stl` ← `link0.dae`, `meshes/panda_link1.stl` ← `link1.dae`,
  `meshes/panda_link2.stl` ← `link2.dae`, `meshes/panda_link3.stl` ← `link3.dae`,
  `meshes/panda_link4.stl` ← `link4.dae`, `meshes/panda_link5.stl` ← `link5.dae`,
  `meshes/panda_link6.stl` ← `link6.dae`, `meshes/panda_link7.stl` ← `link7.dae`,
  `meshes/panda_hand.stl` ← `hand.dae` and `meshes/panda_leftfinger.stl` ← `finger.dae`.
- `meshes/panda_rightfinger.stl` is `finger.dae` rotated by π about z, the placement the
  upstream `hand.xacro` gives the right finger.
- Simplified versions of the upstream visual meshes, first committed to this repository by
  NVIDIA; no record of how they were generated survives (see "Modifications by NVIDIA"):
  `meshes/panda_hand_simple.stl` and `meshes/panda_hand_simple_v2.stl` ← `hand.dae`,
  `meshes/panda_link5_simple.stl` and `meshes/panda_link5_simple_v2.stl` ← `link5.dae`,
  `meshes/panda_link6_simple.stl` and `meshes/panda_link6_simple_v2.stl` ← `link6.dae`,
  `meshes/panda_link7_simple.stl` ← `link7.dae`.
- The origins of `panda_joint1` … `panda_joint7` and their limits (lower, upper, effort,
  velocity) in every URDF here equal those in `panda_arm.xacro` at the revision above, each
  value within 1e-6.

The 18 Panda mesh files are byte-identical to the copies in `urdf/franka/meshes/` of the `franka` tree.

The twelve `robotiq_*.stl` files listed under "Robotiq mesh conversion and
simplification" below derive from these Isaac Sim 5.1 parts (SHA256 of each USD file):

- `Defeatured_2F_85_PAD_OPEN_basestep_JFX.usd`: `65ab3ec6f3d5b02fda2ab408d3a42e8857ca5cb157d8e3f2d00451d89369d531`
- `Defeatured_2F_85_PAD_OPEN_Finger1step_JFT.usd`: `446419dcab650d66482157f7c009a058a269d3f112549b5f3774cbbaf52f4f33`
- `Defeatured_2F_85_PAD_OPEN_finger2step_JFP.usd`: `5c71d8ea3eef8f985092eb75f74124d299960531f0518047d33187e015cc50cb`
- `Defeatured_2F_85_PAD_OPEN_finger3step_JFL.usd`: `88e81d87b4802684c2b035d72a01ff181b8b8df64c01854891c2feec1ffc5a4d`
- `Defeatured_2F_85_PAD_OPEN_finger4step_JFH.usd`: `65353dd1e6179373a26762fc005c6fb43f65142ccc8707f9a09bb2e0131805e5`
- `Defeatured_2F_85_PAD_OPEN_fingertipsstep_JFD.usd`: `8a291a7b7a8ba6a2e1762e7d4bb937828c99f929edd8f82fdbd1cb9f1b51da18`

**Robotiq gripper source materials: copyright Robotiq.** NVIDIA converted and
modified those materials as described below.

## Modifications by NVIDIA

For the covered upstream files it names, this section is the notice, under section
4(b) of the Apache License 2.0, that they were changed and how: the mesh conversion and
mesh simplification entries. The Robotiq conversion and simplification entry describes
the changes to the parts in the Robotiq row of "Upstream sources". The other entries are
NVIDIA additions; the URDFs carry the joint values listed under "Files covered".

- **Mesh conversion.** The ten converted Panda meshes and `meshes/panda_rightfinger.stl`
  listed under "Files covered" are the upstream COLLADA meshes written as STL, the right
  finger rotated by π about z; their geometry is not otherwise changed.
- **Mesh simplification.** The seven `*_simple*.stl` meshes are decimated versions of the
  upstream visual meshes: 0.8–6.6 % of each mesh's vertices coincide with upstream visual
  vertices within 1e-6 m, and every vertex lies within 1.72 mm of the upstream surface
  (measured on 2026-11-26). They were first committed to this repository by NVIDIA; no
  record of the tool or settings that generated them survives. `droid_body_points.urdf`
  uses `meshes/panda_hand_simple_v2.stl`, `meshes/panda_link5_simple_v2.stl`,
  `meshes/panda_link6_simple_v2.stl` and `meshes/panda_link7_simple.stl` as lighter
  geometry; no file in this repository references `meshes/panda_hand_simple.stl`,
  `meshes/panda_link5_simple.stl` or `meshes/panda_link6_simple.stl`.
- **Robot assembly and control frames.** `droid_robotiq.urdf` combines the Panda arm
  and Robotiq gripper, with mounting geometry, gripper mimic joints, collision
  spheres and control frames. Its gripper closes about the (0, 0, -1) axis over a
  `robotiq_finger_joint` range of [0, 0.8]. The tree also retains
  `droid_body_points.urdf`, `collision_spheres_gripper.urdf` and `sphere_gen_config.yaml`
  for body-point and sphere geometry.
- **URDF stripping and USD conversion.** `droid_robotiq_no_spheres.urdf` removes
  body-point sphere links for import. `USD/droid_sim/droid_robotiq.usd`
  is generated from it by fabrics-sim's `scripts/urdf_to_usd.py` using the Isaac URDF importer,
  including importer payloads and `baseFixture={floating,fixed}` variants.
- **USD delta layers.** `USD/droid_sim/droid_fabrics_delta.usda` adds fabric frames and home pose;
  `USD/droid_sim/droid_physics_delta.usda` supplies drive gains, force limits, initial joint state
  and solver settings; `USD/droid_sim/droid_rl_delta.usda` supplies the RL reset pose. These layers
  compose over the imported base into the fabric, physics, RL and full profiles in
  `USD/droid_sim/`, whose `CHANGELOG.md` describes the composition.
- **Collision-sphere set.** `collision_spheres/droid.usda` carries the ordered
  sphere geometry consumed by the fabric.
- **Robotiq mesh conversion and simplification.** These twelve meshes derive from
  the Isaac Sim 2F-85 parts, tessellated from Robotiq's defeatured STEP model:
  `meshes/robotiq_base_link.stl`,
  `meshes/robotiq_housing.stl`,
  `meshes/robotiq_left_inner_finger.stl`,
  `meshes/robotiq_left_inner_finger_collision.stl`,
  `meshes/robotiq_left_inner_knuckle.stl`,
  `meshes/robotiq_left_outer_finger.stl`,
  `meshes/robotiq_left_outer_knuckle.stl`,
  `meshes/robotiq_right_inner_finger.stl`,
  `meshes/robotiq_right_inner_finger_collision.stl`,
  `meshes/robotiq_right_inner_knuckle.stl`,
  `meshes/robotiq_right_outer_finger.stl` and
  `meshes/robotiq_right_outer_knuckle.stl`.
  NVIDIA exported the meshes to STL and moved their origins to joint pivots. The base
  link is the `basestep` part; on each side the outer knuckle is `Finger1step`, the
  outer finger `finger2step`, the inner knuckle `finger3step`, and the inner finger
  merges `finger4step` and `fingertipsstep`; the housing merges `basestep` with a left
  and a right copy of all five finger parts. The two 494-triangle collision meshes
  simplify the 3332-triangle inner fingers, preserving their bounding boxes. Measured
  on 2026-11-28 against the parts above: each of the ten non-collision meshes has the
  triangle count and sorted edge-length multiset of its parts. Each of them except the
  housing also matches its parts' triangles after a rigid fit, every vertex within
  1e-6 m; the housing joins eleven part copies, so no single rigid fit applies. Each
  collision finger's bounding box matches its inner finger's within 1e-9 m.
  `droid_body_points.urdf` references the housing.
- **Camera mount.** `meshes/camera_link.stl` is a camera housing of about 43 × 90 × 43 mm
  built by NVIDIA. No URDF in this tree references it.
- **Inertials.** The URDF inertial values are NVIDIA's. In `droid_robotiq.urdf` and
  `droid_robotiq_no_spheres.urdf` the inertias of `panda_link0` … `panda_link7` are
  recomputed from the meshes with trimesh against per-link target masses, which are
  NVIDIA-authored values;
  `droid_body_points.urdf` gives one placeholder inertial (0.564 kg) to each of the 17
  links that carry an inertial (`panda_link0` … `panda_link8`, `panda_hand`,
  `right_gripper` and its six axis links).

## droid_fr3 variant

`droid_fr3` is the stock Droid with the joint position limits and link masses of the Franka
Research 3 (FR3) and the stock Franka appearance. Its files are `droid_fr3_robotiq.urdf` and
`droid_fr3_robotiq_no_spheres.urdf`, generated from the stock URDFs by
fabrics-sim's `scripts/build_droid_fr3_urdfs.py`, the `USD/droid_sim/droid_fr3_*.usd` profiles with
their `USD/droid_sim/*_delta.usda` layers, `collision_spheres/droid_fr3.usda`,
`USD/droid_sim/franka_colored_arm.usd` and `USD/droid_sim/droid_appearance_delta.usda`. The variant uses
the meshes of the stock tree, so the upstream sources above cover it. It adds two more:

| Part | Source | Revision | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| FR3 position limits of `panda_joint1` ... `panda_joint7` and masses of `panda_link0` ... `panda_link7` | <https://github.com/frankaemika/franka_description>, `robots/fr3/joint_limits.yaml` and `robots/fr3/inertials.yaml` | `796e9a0078` | Franka Robotics GmbH | Apache-2.0 |
| Franka Panda visual geometry and materials in `USD/droid_sim/franka_colored_arm.usd` | Isaac Sim asset `Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd` (Isaac Sim 5.1 asset pack). The Isaac Sim robot asset documentation lists its source as franka_ros `franka_description` under Apache 2.0 | Isaac Sim 5.1 assets | Franka Emika GmbH (geometry), NVIDIA (USD authoring and materials) | Apache-2.0 (geometry), NVIDIA licence (USD authoring) |

Modifications by NVIDIA for this variant:

- **FR3 limits and masses.** `droid_fr3_robotiq.urdf` and `droid_fr3_robotiq_no_spheres.urdf`
  carry the FR3 position limits in place of the Panda limits and are otherwise the stock URDFs.
  `USD/droid_sim/droid_fr3_plant_delta.usda` authors the FR3 link masses over the imported base. The
  remaining `USD/droid_sim/droid_fr3_*_delta.usda` layers and `collision_spheres/droid_fr3.usda` are NVIDIA's, generated by
  the scripts in fabrics-sim's `scripts/` as `USD/droid_sim/CHANGELOG.md` records.
- **Appearance.** `USD/droid_sim/franka_colored_arm.usd` is the Isaac Sim asset flattened into one layer
  with its geometry and OmniPBR materials unchanged. `USD/droid_sim/droid_appearance_delta.usda` hides the
  STL visuals of `panda_link0` ... `panda_link7` and references the matching link geometry of
  `USD/droid_sim/franka_colored_arm.usd` in their place.
