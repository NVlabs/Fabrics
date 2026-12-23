# Fabrics

<p align="right">
  <a href="https://www.nvidia.com/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/nvidia-logo-white.svg">
      <img src="docs/assets/brand/nvidia-logo.svg" alt="NVIDIA" width="144">
    </picture>
  </a>
</p>

![Fabrics — reactive robot control, batched on the GPU, beside a frame of the project collage of robot arms and hands controlled with geometric fabrics](docs/assets/readme/fabrics-banner.svg)

**Set a target. Avoid the world. Stay within the robot's limits.**

Fabrics is a GPU library of geometric fabrics for robot control. A fabric is a
nonlinear, autonomous second-order differential equation designed to be
provably stable: from a robot's joint state it computes an acceleration that
reaches joint or palm-pose targets while it avoids obstacles and self-collision
and respects joint limits. Fabrics evaluates whole batches of robots at once
with NVIDIA Warp kernels and PyTorch tensors, and ships hand-designed fabric
controllers for five robot configurations.

Fabrics was developed by the [Dex team](https://research.nvidia.com/labs/dex-robotics/) at NVIDIA.

[**Documentation**](https://nvlabs.github.io/Fabrics/) ·
[**Get started**](docs/manual/installation.md) ·
[**Concepts**](docs/manual/concepts.md) ·
[**Robots**](docs/manual/robots.md) ·
[**Cheat sheet**](docs/manual/cheat-sheet.md)

## Features

**One controller per robot, evaluated for every environment in one call.**

| Feature | What you can do | Try it |
| --- | --- | --- |
| **Batched fabrics on the GPU** | Evaluate a fabric for a whole batch of robots per step, and capture the step into a CUDA graph to replay it. | [Run your first fabric](docs/manual/quickstart.md) · [Batches and CUDA graphs](docs/manual/concepts.md#batches-and-cuda-graphs) |
| **Joint and palm-pose targets** | Drive arms by palm pose or joint targets and hands by joint targets or torque, switching action modes without recapturing a graph. | [Action modes](docs/manual/quickstart.md#action-modes) |
| **Collision avoidance** | Keep collision spheres clear of world meshes and of the robot's other body parts; switch avoidance off per body part. | [Robots and worlds](docs/manual/robots.md#worlds) · [Collision spheres](docs/manual/collision-spheres.md) |
| **Joint limits and speed caps** | Barrier terms keep joints inside their limits; velocity caps can be derated per task map and per environment. | [How a fabric works](docs/manual/concepts.md) |
| **Five robot configurations** | Franka, Droid, Droid FR3, KUKA–Allegro and Rizon 4s–Sharpa, with their collision worlds and assets pinned on Hugging Face. | [Robots and worlds](docs/manual/robots.md) |
| **Asset tooling** | Generate palm control frames and collision spheres for a new robot and build its layered USD profiles. | [Palm control frames](docs/manual/palm-control-frames.md) · [Robot USD assets](docs/manual/robot-assets.md) |
| **Isaac Lab playback** | Watch a batch of fabric-driven robots in Isaac Lab with the packaged examples. | [Isaac Lab examples](docs/manual/isaac-lab.md) |

Watch the [project collage](docs/assets/media/fabrics-collage.gif) of simulated
and real arms and hands from earlier research with fabrics; it is not a list of
the configurations this release ships.

## Installation

**With Dex and DexRL**, follow the Installation section of the
[Dex README](https://github.com/NVlabs/Dex#installation): it installs this library
from `release/1.1.0` together with DexRL and Dex in one command, so their pins
resolve together.

**On its own**, clone the release and install it into a Python 3.10 or newer
environment with a CUDA-enabled PyTorch if you want to use a GPU:

```bash
git clone --branch release/1.1.0 https://github.com/NVlabs/Fabrics.git fabrics-sim
cd fabrics-sim
python -m pip install -e .
```

Fabric evaluation needs PyTorch, Warp, Newton and the USD bindings, which the
package installs; it does not need Isaac Sim. Robot assets are downloaded on
first use from the public Hugging Face dataset `nvidia/dex-assets`, with no
token.

| Install option | Adds |
| --- | --- |
| `python -m pip install -e .` | The fabric library and its packaged robot configurations |
| `.[asset-tools]` | `urdfpy` for the URDF authoring helpers; run `./urdfpy_patch.sh` afterwards |
| `.[isaaclab]` | Isaac Lab v3.1.0 at its pinned source revision, for the Isaac Lab examples |

On Jetson, install the platform's CUDA PyTorch first. See
[installation](docs/manual/installation.md) for the requirements, the Jetson notes and the
Isaac Sim setup.

## Run your first fabric

This needs no simulator and no GPU. From the checkout:

```bash
python docs/manual/examples/first_fabric.py
```

It builds a `GlobalFabric` for four Franka arms, sends every joint halfway
between its limits and steps the fabric for two seconds. Among the libraries'
own log lines, it prints:

```text
franka: 4 robots, 9 joints each
start: max joint error 0.785 rad
0.5 s: max joint error 0.383 rad
1.0 s: max joint error 0.010 rad
1.5 s: max joint error 0.000 rad
2.0 s: max joint error 0.000 rad
in collision: False
```

The [quickstart](docs/manual/quickstart.md) explains each step. With a GPU,
Isaac Sim 6.3 and the pinned Isaac Lab v3.1.0 installed, watch a batch of
fabric-driven robots cycle through the action modes:

```bash
python examples/global_fabric_example.py --robot franka --batch_size 2 --viz kit
```

## How the pieces fit

![One fabric step: task maps take the joint state into task spaces, fabric terms there produce metrics and forces, these are pulled back and summed in joint space, and the integrator advances the state](docs/manual/assets/fabric-pipeline.svg)

Each behaviour is written in the space where it is simplest: attractors on palm
control points or joints, barriers on distances to joint limits, repulsion on
collision-sphere distances. Task maps carry the joint state into those spaces;
the base fabric pulls every term's metric and force back to joint space and sums
them, and the integrator turns the result into the next state. `GlobalFabric`
assembles these pieces from a robot configuration. Your code owns the loop:
targets, world object poses and what is done with the resulting state, whether
that is integrating it directly or sending it to a simulator or a robot.

## Documentation

| Start here | Continue with |
| --- | --- |
| **Get started** | [Installation](docs/manual/installation.md) · [Run your first fabric](docs/manual/quickstart.md) · [Isaac Lab examples](docs/manual/isaac-lab.md) |
| **Concepts** | [How a fabric works](docs/manual/concepts.md) · [Robots and worlds](docs/manual/robots.md) |
| **Asset tooling** | [Asset trees](docs/manual/asset-trees.md) · [Palm control frames](docs/manual/palm-control-frames.md) · [Collision spheres](docs/manual/collision-spheres.md) · [Robot USD assets](docs/manual/robot-assets.md) |
| **Reference** | [Cheat sheet](docs/manual/cheat-sheet.md) · [Development and tests](docs/manual/development.md) |

## Development

Run the unit suite from the checkout:

```bash
python -m pip install pytest
python -m pytest tests/
```

The default suite needs no Kit application; the opt-in simulator checks are in
[Isaac Lab examples](docs/manual/isaac-lab.md#simulator-checks). The documentation
builds without a simulator or PyTorch; see
[development and tests](docs/manual/development.md#documentation) to build,
check and preview it. The included
[GitHub Pages workflow](.github/workflows/docs-pages.yml) publishes the manual
for a published release or a manual run.

## License

See the [NVIDIA License](LICENSE), [third-party notices](NOTICE) and
[third-party source attribution](THIRD_PARTY.md). The robot and object asset
trees are fetched separately and keep their own terms, recorded in
[`licenses/assets/`](licenses/assets). Installation may download additional
third-party open source software; review its license terms before use. The
[banner provenance](docs/assets/readme/PROVENANCE.txt) records the source of the
README artwork.
