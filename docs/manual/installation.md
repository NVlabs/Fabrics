<div id="install-fabrics"></div>

# Install Fabrics

Fabrics is a Python library. Fabric evaluation needs PyTorch, NVIDIA Warp,
Newton and the USD bindings; it does not need an Isaac Sim application. The
Isaac Lab examples and the asset converters need Isaac Sim in addition.

**Learning path · 1 of 2:** installation → [first fabric](quickstart.md). This
page is complete when `fabrics_sim` imports in the environment you will use.

## Choose a route

| You want to | Install |
| --- | --- |
| Use Fabrics with Dex and DexRL | Follow the [Dex installation guide](https://github.com/NVlabs/Dex#installation). It installs this library from `release/1.0.0` together with DexRL and Dex in one command, so their pins resolve together. Then skip to [Check the installation](#check-the-installation). |
| Use Fabrics on its own | Install it into a Python 3.10 or newer environment, as below. |

## Install the library

Clone the public release and install it in the activated environment:

```bash
git clone --branch release/1.0.0 https://github.com/NVlabs/Fabrics.git fabrics-sim
cd fabrics-sim
python -m pip install -e .
```

To run fabrics on a GPU, the environment needs a CUDA-enabled PyTorch build
that matches your driver; install it first if pip would choose another. The package
[`setup.py`](../../setup.py) declares the runtime requirements:

| Requirement | Used for |
| --- | --- |
| `torch>=2.4.0` | Batched tensors and autograd |
| `warp-lang>=1.10.0` | Kinematics, collision queries and fabric kernels |
| `newton>=1.1`, `usd-core>=25.5` | Reading each robot's USD: joint topology, limits, task frames, mimic joints and inertials |
| `huggingface_hub>=1.22`, `hf_xet>=1.6` | Fetching the pinned robot and object [asset trees](asset-trees.md) |
| `pyyaml`, `trimesh`, `scipy`, `numpy>=1.23.5` | Configuration, meshes and numerics |

Keep the checkout: the [examples](isaac-lab.md), the asset scripts and this
manual's commands run from it.

### Optional extras

| Install option | Adds |
| --- | --- |
| `python -m pip install -e .` | The fabric library and its packaged robot configurations |
| `.[asset-tools]` | `urdfpy`, for the URDF authoring helpers and URDF parity tests. Run `./urdfpy_patch.sh` afterwards. |
| `.[isaaclab]` | The Isaac Lab packages at the source revision this release is tested with, for the [Isaac Lab examples](isaac-lab.md) |

The `asset-tools` extra needs a NetworkX/NumPy compatibility patch for
`urdfpy`. Apply it in the same environment:

```bash
python -m pip install -e '.[asset-tools]'
./urdfpy_patch.sh
```

In the official Isaac Sim container, use `./urdfpy_patch.sh --docker`. A
runtime-only install may run the script too: it skips the patches when `urdfpy`
is absent. The fabric runtime never imports `urdfpy`.

### Jetson (aarch64)

On aarch64, `pip install .` skips `torch`: install the platform's CUDA build of
PyTorch first. It installs `usd-core` only on Python 3.11 or newer, the oldest
with an aarch64 wheel. Jetson Thor (JetPack 7, Python 3.12) gets it. On Jetson
Orin (JetPack 6, Python 3.10) URDF kinematics work, and the packaged USD robot
configurations fail at load with an error that names `usd-core`.

## Assets download on first use

Robot USDs, URDFs, collision spheres and the primitive world objects are not in
the repository or the wheel. The first fabric you build downloads the pinned
folders from the public Hugging Face dataset
[`nvidia/dex-assets`](https://huggingface.co/datasets/nvidia/dex-assets) into
the Hugging Face cache (`$HF_HOME`, else `~/.cache/huggingface`). No token or
access request is needed. [Asset trees](asset-trees.md) explains the pins and
how to verify the cache.

## Check the installation

From the checkout, import the fabric class:

```bash
python -c "from fabrics_sim.fabrics.global_fabric import GlobalFabric"
```

Importing Fabrics does not load Newton or the USD bindings; building a fabric
does. Then [run your first fabric](quickstart.md), which needs no simulator and
runs on the CPU.

## With Isaac Sim

The [Isaac Lab examples](isaac-lab.md) run on Isaac Sim 6.2 with Isaac Lab
`v3.0.0`, source revision `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`. That
revision is a source-commit contract, not support for every build labelled 3.0.
The Dex installation installs it already; there, `pip install -e .` keeps its
editable Isaac Lab checkout. Otherwise install Isaac Sim and that Isaac Lab
checkout first, then:

```bash
python -m pip install -e '.[isaaclab]'
```

When a script uses Isaac Sim, start the application before it builds a fabric
or imports Newton or `pxr`, so they share Kit's USD libraries. The examples do
this through `fabrics_sim.utils.isaaclab_launcher`.
