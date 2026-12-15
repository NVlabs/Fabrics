# AGENTS.md — fabrics-sim

GPU-accelerated **geometric fabrics** for robot control. Fabrics are nonlinear, autonomous,
second-order differential equations that are provably stable and exhibit path-consistency
properties; this library runs them on the GPU (via NVIDIA Warp) for large-scale parallelization
and differentiability. It ships hand-derived fabric policies for several robots (reaching while
avoiding collisions and respecting joint limits) and supports trainable neural fabric policies.

Repo-specific guidance below.

## Package layout (`src/fabrics_sim/`)

- **`fabrics/`** — `GlobalFabric`, the configurable policy driven by per-robot config and parameter
  YAMLs.
- **`fabric_terms/`** — individual fabric behaviors: attractor, body-sphere / joint-limit repulsions, …
- **`taskmaps/`** — task-space maps (joint-limit, robot-frame-origins, …) that transform
  configuration space into the spaces where fabric terms act.
- **`energy/`**, **`integrator/`**, **`integration/`** — Riemannian energies and the displacement
  integrator that advance the fabric ODE.
- **`prod/`** — production kinematics (`Kinematics`) and runtime pieces used on-robot.
- **`worlds/`** — collision-world models (`WorldMeshesModel`) for environment / self-collision avoidance.
- **`models/`** — `robot_trees.yaml`, which pins the Hugging Face asset tree of each robot (URDFs,
  xacro, USD, meshes, collision spheres) and of the primitive world objects by dataset, full
  commit and folder; that data lives in the trees, not in git. Code resolves a tree's files with
  `utils/robot_trees.robot_tree_root`, which fetches the pinned folder.
- **`robot_configs/`**, **`fabric_params/`** — per-robot config and fabric-parameter YAMLs
  (collision-sphere frames/radii, palm control-point frames, …).
- **`utils/`**, **`visualization/`** — helpers and rendering.

## Common workflows

Run an example fabric (the Kit visualizer requires the Isaac Sim environment):
```bash
python examples/global_fabric_example.py --robot kuka_allegro --batch_size=10 --viz kit
```

Generating palm control frames, generating collision spheres for a new robot, and regenerating
URDF/USD assets are all script-driven under `scripts/`. See the asset-tooling pages of the manual
(`docs/manual/palm-control-frames.md`, `collision-spheres.md`, `robot-assets.md`) for the exact invocations —
and note that regenerated USD assets require manual inspection in Isaac Sim before uploading
them. Upload a changed tree with `hf upload` to its folder, pin the commit the upload returns in
`models/robot_trees.yaml` and never rewrite a dataset's history: older commits pin older dataset
commits.

## Testing

```bash
pytest tests/
```
The first session fetches the pinned trees into the Hugging Face cache (`$HF_HOME`, else
`~/.cache/huggingface`) from the public Hugging Face dataset `nvidia/dex-assets`; no token or
access request is needed.
Test files are named `*_test.py` (per `pyproject.toml`). Many examples and asset-regeneration steps
need Isaac Sim + a GPU; keep those out of the default unit run.

The `test_*.py` scripts are opt-in diagnostics. Do not rename them to `*_test.py`:
several perform simulator work at import time and would run during collection.
`./run_tests.sh --isaacsim` explicitly runs `tests/test_physics_tracking_isaacsim.py`.

## Environment

Fabric evaluation uses Warp, PyTorch, Newton and USD bindings in a CUDA environment;
it does not require an Isaac Sim application. Install with `pip install .` (add `-e`
for editable). URDF authoring helpers use the optional `asset-tools` extra and
`./urdfpy_patch.sh` for NetworkX/NumPy compatibility; runtime-only installs skip
those patches when `urdfpy` is absent. See `docs/manual/installation.md` for full setup and the
separate Isaac Sim requirements for physics examples and asset conversion.
