<div id="isaac-lab-examples"></div>

# Isaac Lab examples

The packaged examples run a `GlobalFabric` on the GPU and show the robots it
moves in an Isaac Lab scene. They need a GPU and the pinned Isaac Lab;
[Run your first fabric](quickstart.md) needs neither.

## Prerequisites

The examples run on **Isaac Sim 6.2** with **Isaac Lab `v3.0.0`**, source
revision `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`. The `isaaclab` extra in
[`setup.py`](../../setup.py) pins the Isaac Lab packages to that revision. This is
a source-commit contract, not support for every build labelled 3.0.

- **In the Dex workspace**, the [Dex installation guide](https://github.com/NVlabs/Dex#installation)
  installs Isaac Lab already. Use `pip install -e .` there, which keeps its
  editable Isaac Lab checkout.
- **On its own**, install Isaac Sim and the dependencies of that Isaac Lab
  checkout first, then install Fabrics with `pip install -e '.[isaaclab]'`.

The examples fix their fabric device to `cuda:0`.

## Run the global fabric example

```bash
python examples/global_fabric_example.py --robot franka --batch_size 2 --viz kit
python examples/global_fabric_example.py --robot franka --batch_size 2 --viz none
```

With `--viz kit` the example starts Isaac Sim and plays the fabric's joint
states back kinematically in a Kit window, with the target and current palm
frames drawn for each arm. With `--viz none` it runs the same fabric loop without
starting Isaac Sim; it still imports Isaac Lab to read its launcher options.
The loop runs 4,800 control steps at 60 Hz, 80 seconds of fabric time. It
spends ten seconds in each of the four target modes in turn and changes the
targets while in each: `cspace_pos`, `arm_pose_other_cspace_pos`,
`arm_pose_other_torque` and `torque` (see [action modes](quickstart.md#action-modes)).
`--robot` takes any [packaged configuration](robots.md). Other options:

| Option | Effect |
| --- | --- |
| `--batch_size N` (alias `--num_envs`) | Number of cloned environments and fabric batch size |
| `--cuda_graph` | Capture the fabric step into a CUDA graph and replay it |
| `--measure_fps` | Report end-to-end control-loop throughput |
| `--vis_col_spheres` | Show the robot's collision spheres |
| `--hold` | Hold the initial configuration: no mode cycling or target sampling |
| `--pose_updown` | Pose-only mode: palm targets oscillate up and down |
| `--dynamic_walls` | Move the walls with sine waves, as dynamic obstacles |
| `--empty_world` | Use an empty world instead of the robot's `_boxes` world |
| `--decimation D` | Divide every attractor velocity cap by `D` |
| `--physics` | Isaac Lab physics backend: `physx` (default), `mjwarp`, `newton_mjwarp` or `ovphysx` |

The remaining options come from Isaac Lab's launcher; run the example with
`--help` for the list. `examples/franka_fabric_example.py` and
`examples/droid_fabric_example.py` are robot-specific variants of the same
loop. `examples/isaac_sinusoidal_tracking_example.py` drives joints with
sinusoidal position targets and measures PhysX tracking error.

## How the runtime fits together

The examples use `IsaacLabRobotRuntime` for kinematic playback and physics
tracking. Launch the app through `fabrics_sim.utils.isaaclab_launcher` before
importing Isaac Lab or USD-dependent runtime modules.

Robot topology, inertials, colliders and nominal drive gains come from the
selected USD profile. Runtime code selects variants, builds an Isaac Lab
articulation, maps configured joint order to simulation order, and sends state
or actuator commands. Mimic robots pass the expanded full joint state. Initial
joint positions come from authored state or drive targets, projected into USD
limits, so zero is not assumed valid for every joint. After simulator warmup the
runtime restores that pose and zero velocity.
Kinematic playback keeps the root at its environment origin when omni joints
exist in the articulation; only virtual base coordinates teleport the root.
Physics submits actuator effort and the current base wrench before every substep.
Articulation discovery reads the supplied USD stage, so independent stages do
not accidentally use the application's current stage.

Each robot lives under `/World/envs/env_N/Robot`. The clone plan is published
before Isaac Lab initializes its physics backends. World-side fixed-joint frames
are placed in the consuming stage before replication; their authored coordinates
do not follow a translated robot reference automatically. Asset files are never
modified by the runtime. Collision spheres use optional markers and start hidden.

World objects use batched Isaac Lab rigid bodies. Initial poses come from each
environment's live world-model slot; `object_handles` updates the same body that
provides its collision shape and rendered geometry. Window close and Escape
request runtime shutdown.

Authored USD drive gains and effort limits determine actuator behaviour.
Gravity compensation uses the composed USD inertials. Joint pivots include USD
child-frame offsets.

## Simulator checks

The default unit suite needs no Kit application; see
[Development and tests](development.md). These opt-in checks need Isaac Sim and
a GPU.

The clone integration check verifies finite states, initial environment offsets,
and fixed-root separation after stepping:

```bash
python tests/isaac_robot_env_spawn_runner.py \
  --robots franka kuka_allegro droid rizon4s_sharpa \
  --num_envs 2 --steps 30 --viz none --physics physx
```

The world-object check drops probes at the moved and former object locations to
verify actual contact, per-environment placement and exit handling:

```bash
python tests/isaac_runtime_world_runner.py --viz none --physics physx --device cuda:0
python tests/isaac_runtime_world_runner.py --viz none --physics physx --device cpu
```

CPU runs additionally check PhysX raycasts. The CPU scene-query cache can retain
old poses after GPU tensor writes, so the GPU check tests physical contacts
directly. `--viz kit` also exercises keyboard subscription and cleanup.

The simulator tracking suite checks random position targets and per-joint
sinusoidal trajectories. Continuous trajectories supply both position and
velocity targets, matching the runtime's actuator commands:

```bash
./run_tests.sh --isaacsim
```

The live bridge checks cover USD collision geometry, cloned environment offsets,
object teleports, velocity resets, collision masking and CUDA graph replay:

```bash
python tests/test_bridge_isaacsim.py --viz none --physics physx
python tests/test_register_from_usd_isaacsim.py --viz none --physics physx
python tests/test_bridge_interactive_scene.py --viz none --physics physx
python tests/test_fabric_sphere_viz_isaacsim.py --viz kit --physics physx
```

The last check needs the Kit visualizer because it inspects the rendered marker
geometry; with `--viz none`, Isaac Lab does not create that visualization backend.
