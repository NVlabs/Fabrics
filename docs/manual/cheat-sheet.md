<div id="cheat-sheet"></div>

# Cheat sheet

Run these from the **Fabrics checkout**.

## Install and check

| Task | Command |
| --- | --- |
| Install the library | `python -m pip install -e .` |
| Add the URDF authoring tools | `python -m pip install -e '.[asset-tools]'`, then `./urdfpy_patch.sh` |
| Add the pinned Isaac Lab packages | `python -m pip install -e '.[isaaclab]'` |
| Check the import | `python -c "from fabrics_sim.fabrics.global_fabric import GlobalFabric"` |

## Run a fabric

```bash
python docs/manual/examples/first_fabric.py
python docs/manual/examples/first_fabric.py --robot droid --device cuda:0
python examples/global_fabric_example.py --robot franka --batch_size 2 --viz kit
python examples/global_fabric_example.py --robot franka --batch_size 2 --viz none --cuda_graph --measure_fps
```

## Build a fabric in Python

```python
from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

world = WorldMeshesModel(batch_size, max_objects_per_env=20, device=device, world_filename="franka_boxes")
fabric = GlobalFabric("franka.yaml", batch_size, device, timestep)
integrator = DisplacementIntegrator(fabric)

fabric.set_action_mode("cspace_pos")
fabric.set_features(targets, q, qd, *world.get_object_ids())
q, qd, qdd = integrator.step(q, qd, qdd, timestep)
```

| Need | Use |
| --- | --- |
| Joint limits, joint names, joint count | `fabric.lower_joint_limits()`, `fabric.upper_joint_limits()`, `fabric.get_joint_names()`, `fabric.num_joints` |
| Body parts | `fabric.arm_parts`, `fabric.cspace_parts`, `fabric.get_body_part_names()` |
| Palm pose of an arm | `fabric.get_palm_pose(q, orientation_convention, arm_name)` |
| Collision state | `fabric.collision_status`, `fabric.get_collision_debug_state()` |
| Switch one arm to joint targets | `fabric.set_arm_cspace_control(arm_name)` |
| Derate speed caps | `fabric.speed_controlled_taskmaps()`, `fabric.set_speed_scale(scale, taskmap_names)` |
| Capture a CUDA graph | `fabrics_sim.utils.utils.capture_fabric(fabric, q, qd, qdd, timestep, integrator, inputs, device)` |
| Turn off avoidance for a part | `GlobalFabric(..., collision_avoidance={"right_hand": False})` |
| Override configuration values | `GlobalFabric(..., robot_config_overrides={...}, fabric_param_overrides={...})` |

## Where things live

| What | Where |
| --- | --- |
| Robot configurations | `src/fabrics_sim/robot_configs/` |
| Fabric parameters | `src/fabrics_sim/fabric_params/` |
| Collision worlds | `src/fabrics_sim/worlds/` |
| Asset tree pins | `src/fabrics_sim/models/robot_trees.yaml` |
| Asset cache | `$HF_HOME`, else `~/.cache/huggingface` |
| Asset scripts | `scripts/` |

## Assets

```bash
python scripts/generate_palm_control_frames.py --urdf_dir DIR --urdf_name NAME --hands right:PALM:INDEX:MIDDLE --mode print
python scripts/generate_collision_spheres.py init --models-dir "$MODELS_DIR" --urdf URDF --output_config CONFIG
python scripts/generate_collision_spheres.py generate CONFIG --models-dir "$MODELS_DIR" --dry_run
python scripts/build_robot_usds.py --models-dir "$MODELS_DIR"
```

## Tests and documentation

```bash
python -m pytest tests/
./run_tests.sh --isaacsim
make docs-check DOCS_PYTHON=.venv-docs/bin/python
```
