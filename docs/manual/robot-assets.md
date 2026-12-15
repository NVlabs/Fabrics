<div id="robot-usd-assets"></div>

# Robot USD assets

The robot USD stack is generated in layers. Keep robot-specific physics values
out of runtime visualizers; runtime code should select a profile, fixed/floating
variant, and visualizer backend, then let the composed USD define physics.

Generators require `--models-dir "$MODELS_DIR"`, a writable working copy outside
the Hugging Face cache. See [working copies](asset-trees.md#working-copies-for-asset-regeneration).
The complete pipeline needs every robot tree pinned in
`src/fabrics_sim/models/robot_trees.yaml` combined in that directory.

## Layer order

For single-base robots:

1. OEM URDF -> base USD via `scripts/urdf_to_usd.py`
2. Droid FR3 URDFs from the stock Droid ones via `scripts/build_droid_fr3_urdfs.py`
3. Droid appearance delta via `scripts/build_droid_appearance_delta.py`
4. Droid FR3 plant delta and its base via `scripts/build_droid_fr3_plant_delta.py`
5. physics delta via `scripts/build_physics_delta.py`
6. fabrics delta via `scripts/build_fabrics_delta.py`
7. RL delta via `scripts/build_rl_delta.py`
8. thin profiles via `scripts/build_profiles.py`
9. changelog refresh via `scripts/build_robot_changelogs.py`

`scripts/build_robot_usds.py` runs every step after the base import in this order
(`DELTA_CHAIN`). A generator runs before every layer that composes its output.

Generated profiles compose strongest-to-weakest:

- `<robot>_physics.usd`: physics delta, base USD
- `<robot>_fabric.usd`: fabrics delta, physics delta, base USD
- `<robot>_rl.usd`: RL delta, physics delta, base USD
- `<robot>_full.usd`: RL delta, fabrics delta, physics delta, base USD
- `<robot>_spawn.usd`, only for a spec with a `spawn_profile` name: simulation
  delta, appearance delta, base USD, with no physics delta, for a simulator that
  brings its own drives. `droid_fr3` has one.

Two physics-spec keys add layers to this stack:

- `appearance_delta`: a visual-only layer composed directly above the base in
  every profile. `droid` and `droid_fr3` compose `droid_appearance_delta.usda`.
- `sim_delta`: a simulation-only layer composed below the physics delta and
  above the appearance delta in the physics, RL and full profiles, not in the
  fabric profile. `droid_fr3` composes `droid_fr3_spawn_delta.usda`, which roots
  the articulation on the world fixed joint. The fabric's USD parser needs the
  root on a link.

`droid_fr3` deviates from the single-base stack: it builds on the stock Droid, and its
base `droid_fr3_robotiq.usd` is the plant delta over `droid_robotiq.usd`.

## Add a robot

1. Add the stripped OEM URDF under `$MODELS_DIR/urdf/<robot>/`.
2. Add a recipe to `scripts/robot_autogen.yaml`.
3. Validate the converted base's body relationships, inertials, and visuals.
4. Add a physics spec in `scripts/build_physics_delta.py`.
   - Put drive gains, max force, solver settings, rigid-body properties, and
     collision offsets here.
   - `appearance_delta` and `sim_delta` name optional extra layers (see the
     composition above). A variant that builds on another robot's base points
     `base` at the composed base its own generator writes.
   - Angular drive gains are specified in Isaac Lab/PhysX tensor units
     per-radian; the script writes the USD per-degree values.
5. Add fabrics metadata in `scripts/build_fabrics_delta.py`.
6. Add the profile entry in `scripts/build_profiles.py`.
7. Add or update the robot config in `src/fabrics_sim/robot_configs/`.
   - Do not put physics drive overrides in the runtime config.
   - The config should point to the intended fabric and physics profile names.
8. Add changelog metadata in `scripts/build_robot_changelogs.py`. A variant of an
   existing robot is a `variants` entry of that robot's log and a section of its
   changelog.
9. Add any new generator to `DELTA_CHAIN` in `scripts/build_robot_usds.py`, before
   the layers that compose its output, and pin the order in a test.
10. Run `python scripts/build_robot_usds.py --models-dir "$MODELS_DIR"` with a Python
    that has `pxr`.
11. Inspect the generated assets, stage each robot with its root licence records,
    upload it as in [Asset trees](asset-trees.md#publishing-a-changed-tree), and pin the commit
    the upload returns in `models/robot_trees.yaml`. Run the USD source-of-truth tests and a no-viz
    smoke example against those pins.

## Run the complete pipeline

To exercise the complete pipeline from the fetched URDF inputs, use:

```bash
python scripts/build_robot_usds.py --models-dir "$MODELS_DIR" --base --isaac-python /path/to/isaac/python
python -m pytest tests/
```

The interpreter must have Isaac Sim 6.1 and its URDF importer. Optional
`prepare_script` recipes regenerate the physical input URDF, including Kuka's
explicit opaque material definitions. The conversion
selects `Physics=physx`, restores URDF inertials and gains, authors fixed/floating
variants, and packages all relative dependencies. The Rizon postprocess restores
artist meshes and textures, including the shell rejected by the OBJ importer.
It disables instancing on visual wrappers that need mesh overrides; collider
instances remain shared. Inspect regenerated assets in Isaac Sim before publishing a new asset version
([inspect before publishing](#inspect-before-publishing)).

The default command regenerates deltas, profiles, and changelogs with USD Python
bindings and does not launch Isaac. Build scripts stop on errors.

Physics specs with no gains and RL specs with no home pose abort generation. A prior delta left on disk is not evidence
that the current build succeeded.

Collision sphere frames and radii must have equal nonzero length, unique frame
names, and positive finite radii. Validation happens before replacing the delta.
Only configured control frames and their fixed-joint descendants are demoted to
massless task frames; physical links are not identified by name substrings.
The base-fixture migration command selects assets and root modes from the same
`robot_autogen.yaml` recipes as the converter and validates all requested paths
before rewriting any asset.

Isaac base imports remove the active and stacked Conda executable directories
from their subprocess environment. Unrelated tool directories remain on `PATH`.
The child PYTHONPATH contains only this checkout's src directory for its path
validator; the caller's PYTHONPATH and PYTHONHOME are not inherited. The calling
environment is unchanged.

## Fixed and floating bases

Packaged base USDs carry `baseFixture={fixed,floating}`.

- `fixed`: pins the articulation root to the world with `base_fixture_world_joint`.
- `floating`: leaves the root free and removes the world pin.

Consumers select the authored variants instead of changing articulation topology
at runtime. Solver settings, rigid-body properties, and drive gains belong in the
generated USD stack.

## Validation and compatibility

### Variant configuration

Declare shared asset choices once in the robot config's `usd_variants` mapping.
`kinematics_usd_variants` and `runtime_usd_variants` are additive consumer overrides:
an empty override preserves shared choices. Use those overrides only for intentional
differences such as the controller's fixed root versus a floating simulation root.
`GlobalFabric(robot_config_overrides=...)` also merges these three variant maps
key by key, so changing mesh cooking preserves the configured hand selection.
Structural choices must describe the same robot in both consumers. Unknown variant
sets or values raise an error instead of silently using the asset default.

All generated physics, fabric, and RL profiles provide
`collisionApproximation={authored,convexHull,convexDecomposition}`. `authored` is
the default and preserves imported mesh cooking and instancing. The other choices
override collision meshes only; analytic colliders, visuals, joint limits, drives,
and explicit inertials retain their authored values. Explicit overrides de-instance
collision mesh wrappers so USD can apply the choice; they can change cooking cost,
memory use, contacts, and simulation behavior. Controller collision spheres are
independent of these physics mesh approximations.

```yaml
usd_variants:
  collisionApproximation: convexHull
```

Run `python -m pytest tests/` (see [Development and tests](development.md)). The default suite includes USD composition,
session isolation, random-state URDF/USD FK, Jacobian and velocity comparisons,
child joint-frame offsets, and parser/behavior goldens. CUDA tests require a GPU;
asset regeneration and simulator checks are separate from the default suite.

Regenerate behavior references only for a reviewed, intentional behavior change;
[`tests/goldens/README.md`](../../tests/goldens/README.md) gives the commands.
Compare against the preceding version in the same environment before accepting
changed values. Folded fixed
frames can change parser link counts while configured task frames stay stable.

`GlobalFabric` configs must explicitly declare `kinematics_source`. Existing
URDF callers of `BaseFabric.load_robot` and `Kinematics` remain supported.
Task frames carry zero mass and inertia.

## Rizon 4s Sharpa assets

When changing the Rizon 4s Sharpa adapter, wrist camera, hand or robot assets,
update the source URDF and xacro first:

```bash
cd $MODELS_DIR/urdf/rizon4s_sharpa
xacro rizon4s_sharpa_spheres.urdf.xacro -o rizon4s_sharpa_spheres.urdf
xacro rizon4s_sharpa_no_spheres.urdf.xacro -o rizon4s_sharpa_no_spheres.urdf
```

The hand is the vendor's `right_sharpa_wave_with_flange.urdf` with its flange
link removed: the wrist cylinder seats directly in the wrist adapter. The
NVIDIA-authored adapter meshes come from the adapter CAD document, which is not
checked in, through FreeCAD 1.1. FreeCAD recomputes that document, so pass only a
trusted one. From the Fabrics checkout:

```bash
freecadcmd -P "$PWD/src" scripts/build_rizon4s_wrist_meshes.py --pass --cad /path/to/adapter.FCStd --models-dir "$MODELS_DIR"
```

It writes the visual and decimated collision meshes of the adapter and prints
the adapter inertials to copy into the wrist assembly if the CAD changes. The
wrist camera keeps its optical rigid body, fixed joint, calibration and inertial
values without housing visual or physical-collision meshes. The original ordered
64-sphere controller model remains, including the numeric camera surrogate
fitted from the former housing mesh. The sphere generator overwrites the
complete output from its configured groups, so a full regeneration must keep
that authored numeric sphere explicitly to retain the controller interface (see
[authored spheres](collision-spheres.md#generate-spheres-for-a-new-robot)).

**Robot asset** (what training spawns). One command regenerates
`rizon4s_sharpa_no_spheres/rizon4s_sharpa_no_spheres_generated.usd` from the
URDF, grafts the artist appearance layer (`rizon4s_sharpa_artist_layer.usda` and
`textures/`) on top and verifies the result against the URDF: every link's mass,
inertia, visual and collision geometry, and every joint's limits. The run fails
loudly on any loss.

```bash
OMNI_KIT_ACCEPT_EULA=YES python scripts/generate_rizon4s_sharpa_usd.py --models-dir "$MODELS_DIR"
```

The same command also writes and verifies two alternatives beside the standard
asset:

- `rizon4s_sharpa_no_spheres_visual_instanceable_generated.usd` shares visual
  geometry through native USD instances while keeping physics and sensor body
  paths unique.
- `rizon4s_sharpa_no_spheres_visual_instanceable_compact_generated.usd`
  additionally shares repeated face-corner normals and UVs at vertices, splitting
  vertices at hard edges and texture seams. It preserves every face's positions,
  normals and UVs, material bindings, native instances, collision geometry and
  physics properties.

The compact variant uses the original `textures/` directory without changing any
texture or MDL material; it introduces no decimation, smoothing, texture atlas or
simplified shader. Subdivision meshes, animated or skinned geometry and
unsupported vertex data are left unchanged. Both alternatives use binary USD
encoding, like the standard generated asset: `.usd` does not imply text. To
regenerate only the compact alternative from an existing instanceable asset:

```bash
python scripts/compact_rizon4s_sharpa_visuals.py \
  --input path/to/rizon4s_sharpa_no_spheres_visual_instanceable_generated.usd \
  --output path/to/rizon4s_sharpa_no_spheres_visual_instanceable_compact_generated.usd
```

Keep `textures/` beside the generated files when distributing them. The
generator preserves relative dependency paths when writing into a different
directory. For textual inspection, `usdcat asset.usd -o inspection.usda` exports
a readable representation.

**Runtime profiles** share the converted base at
`$MODELS_DIR/USD/rizon4s_sharpa/rizon4s_sharpa.usd` and are rebuilt by the
[complete pipeline](#run-the-complete-pipeline). `scripts/urdf_to_usd.py` imports
`fabrics_sim.utils.path_utils`, so the Isaac interpreter needs `huggingface_hub`
too:

```bash
/path/to/isaac/python -m pip install 'huggingface_hub>=1.22'
```

The converter imports a free articulation and authors
`baseFixture={fixed,floating}`. The fixed variant pins the base link to the
world; both variants keep the articulation root on that link by default. Select
variants before simulation initialization. Recipes in
[`scripts/robot_autogen.yaml`](../../scripts/robot_autogen.yaml) record
exceptions. Two helpers check and flatten a converted asset:

```bash
python scripts/verify_usd_against_urdf.py --usd PATH --urdf PATH
python scripts/flatten_usd_bodies.py --usd PATH
```

Collision-sphere coverage is a separate fabric-avoidance artifact
(`rizon4s_collision_spheres.urdf`, `rizon4s_sharpa_fabric_params.yaml`),
regenerated only by `generate_collision_spheres.py` when the sphere model is
intentionally being changed. Update the USD geometry and the affected sphere
groups when a configured mesh changes.

## Inspect before publishing

Open every regenerated USD in Isaac Sim before uploading it, for example:

```bash
<isaac-sim>/isaac-sim.sh $MODELS_DIR/USD/rizon4s_sharpa/rizon4s_sharpa_physics.usd
```

For the Rizon 4s Sharpa, check that:

- the wrist adapter sits flush on the arm flange, with the hand's wrist seated
  in it;
- the camera optical frame sits in the mount pocket, looking at the palm;
- the Rizon arm and Sharpa hand textures load without black or pink materials.
  The wrist, hand shell and distal links post-date the artist layer and render
  on a constant brushed-metal material matched to the hand textures, the
  fingertip pads on a matte grey and the printed adapter in Jade White;
- Show Colliders displays collision geometry in the expected link frames.

Then stage each robot with its root licence records and
[publish its tree](asset-trees.md#publishing-a-changed-tree).
