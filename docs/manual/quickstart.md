<div id="first-fabric"></div>

# Run your first fabric

Build a `GlobalFabric` for a batch of Franka arms, give every joint a target and
step the fabric until the arms arrive. The script needs no simulator and no GPU.

**Learning path · 2 of 2:** [installation](installation.md) → first fabric.
Afterwards, [watch the same controller in Isaac Lab](isaac-lab.md) or read
[how a fabric works](concepts.md).

## 1. Run the script

From the **Fabrics checkout**, in the environment you installed into:

```bash
python docs/manual/examples/first_fabric.py
```

The first run downloads the Franka asset tree and the primitive objects into the
Hugging Face cache and compiles the Warp kernels; later runs reuse both. Among Warp's and Newton's own
log lines, it prints:

```text
franka: 4 robots, 9 joints each
start: max joint error 0.785
0.5 s: max joint error 0.383
1.0 s: max joint error 0.010
1.5 s: max joint error 0.000
2.0 s: max joint error 0.000
in collision at any step: False
```

Four arms, seven arm joints and two finger joints each, reach their target in
about one and a half simulated seconds without touching the table in their world.
The joint error is the largest over all joints: radians for the revolute arm
joints, metres for the prismatic fingers.

## 2. Read what it does

The script is [`docs/manual/examples/first_fabric.py`](examples/first_fabric.py).
It builds three objects:

```{literalinclude} examples/first_fabric.py
:language: python
:start-at: timestep_s = 1 / 60
:end-at: integrator = DisplacementIntegrator(fabric)
```

- `WorldMeshesModel` loads the world `franka_boxes` from
  `src/fabrics_sim/worlds/` for every environment of the batch.
- `GlobalFabric` reads `src/fabrics_sim/robot_configs/franka.yaml` and its fabric
  parameters and builds the controller for that robot. `graph_capturable=False`
  evaluates it eagerly, which is what a CPU run needs; the default prepares it for
  CUDA graph capture.
- `DisplacementIntegrator` turns the fabric's acceleration into the next joint
  position and velocity.

The fabric starts from the robot's default configuration. Each body part gets a
target: here every joint is sent halfway between its limits.

```{literalinclude} examples/first_fabric.py
:language: python
:start-at: q = fabric.default_config.clone()
:end-at: fabric.set_action_mode("cspace_pos")
```

`set_features` needs a joint target for every body part and a palm pose for
every arm, whatever the action mode; the `torque` entry is optional. `set_action_mode("cspace_pos")` decides which of them act: in
this mode every body part tracks its joint-space (`_cspace`) target; the palm
pose (`_pose`) targets and the torque are ignored.

Each step passes the targets, the current state and the world's objects to the
fabric, then integrates:

```{literalinclude} examples/first_fabric.py
:language: python
:start-at: object_ids, object_indicator
```

`collision_status` holds one flag per environment for the state last passed to
`set_features`: true when any of the robot's collision spheres has a negative
signed distance to an obstacle or to a sphere of another body part it is paired
with. The script accumulates it over every state it evaluates, the final pose
included, so the last line reports a contact at any point of the rollout.

## 3. Change one thing

Pick another packaged robot or a GPU:

```bash
python docs/manual/examples/first_fabric.py --robot kuka_allegro
python docs/manual/examples/first_fabric.py --robot franka --device cuda:0 --batch_size 1024
```

`--robot` takes any configuration in
[`src/fabrics_sim/robot_configs/`](robots.md) whose collision world is named
after it, `<robot>_boxes`. A target halfway between the joint
limits is a check of the pipeline, not a task: on some robots the fabric takes
longer than two seconds to reach it, or it brings the robot into contact with
its world, and the script reports what happens rather than asserting success.

## Action modes

`set_action_mode` selects which targets a `GlobalFabric` follows. Joint limits,
collision avoidance and the geometric terms act in every mode.

| Mode | Arms follow | Other body parts follow |
| --- | --- | --- |
| `cspace_pos` | Joint targets (`<arm>_cspace`) | Joint targets (`<part>_cspace`) |
| `arm_pose_other_cspace_pos` | Palm pose targets (`<arm>_pose`: position and ZYX Euler angles) | Joint targets |
| `arm_pose_other_torque` | Palm pose targets, plus any `torque` entries on arm joints | The `torque` input |
| `torque` | The `torque` input | The `torque` input |
| `none` | No caller target: the attractors and the torque input are off; the geometric joint-space attraction toward the rest posture (the default configuration unless `set_geom_cspace_rest_config` changes it) stays on | No caller target |

In `arm_pose_other_torque` the `torque` input reaches every joint, arms
included: zero its arm entries to drive the arms by palm pose alone, as
`examples/global_fabric_example.py` does.

Change the mode outside a captured CUDA graph; a graph replays the new mode
without recapture. A fabric built with `cspace_only=True` has no palm task maps and
refuses the two palm-pose modes.

## Next steps

- [Watch the controller in Isaac Lab](isaac-lab.md) with the packaged example,
  which cycles through the four target modes.
- [Learn how the fabric is assembled](concepts.md) from task maps, terms and
  energies.
- [See what each robot configuration declares](robots.md).
