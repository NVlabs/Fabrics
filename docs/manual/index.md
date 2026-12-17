<div id="fabrics"></div>

# Fabrics

```{raw} html
<section class="dex-landing-hero" aria-label="Build with Fabrics">
  <p class="dex-eyebrow">GEOMETRIC FABRICS FOR ROBOT CONTROL</p>
  <h2>Reactive robot control,<br>batched on the GPU.</h2>
  <p class="dex-hero-lead">Reach targets, avoid collisions and respect joint limits in thousands of environments at once. Fabrics evaluates geometric fabric controllers with NVIDIA Warp and PyTorch, from a CPU check to a batched GPU policy layer.</p>
  <nav class="dex-hero-actions" aria-label="Start using Fabrics">
    <a class="dex-action-primary" href="installation/">Install Fabrics <span aria-hidden="true">→</span></a>
    <a class="dex-action-secondary" href="quickstart/">Run your first fabric</a>
  </nav>
  <p class="dex-hero-methods">Attractors <span>·</span> Joint limits <span>·</span> Collision spheres <span>·</span> CUDA graphs</p>
</section>
<nav class="dex-package-strip" aria-label="Framework layers">
  <a href="https://isaac-sim.github.io/IsaacLab/"><b>Isaac Lab <span aria-hidden="true">↗</span></b> Simulate the world</a><i aria-hidden="true">→</i>
  <span aria-current="page"><b>Fabrics</b> Shape the motion</span><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/DexRL/"><b>DexRL <span aria-hidden="true">↗</span></b> Define the learning</a><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/Dex/"><b>Dex <span aria-hidden="true">↗</span></b> Build, train and deploy the task</a><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/DexScale/dex-scale/"><b>DexScale <span aria-hidden="true">↗</span></b> Run it at scale</a>
</nav>

<section class="dex-manual-media" aria-label="Geometric fabrics in simulation and on hardware">
  <div class="dex-media-heading"><span>FROM THE PROJECT ARCHIVE</span></div>
  <div class="dex-manual-showcase dex-single-figure">
    <figure>
      <img src="_static/media/fabrics-collage.gif" alt="A six-panel collage of simulated and real robot arms and hands moving under geometric fabric control" loading="lazy">
      <figcaption><strong>Geometric fabrics at work</strong><span>Simulated and real arms and hands from earlier research with fabrics.</span></figcaption>
    </figure>
  </div>
  <p class="dex-media-note">The collage predates this release. The robots it shows are not a list of supported configurations; see <a href="robots/">Robots and worlds</a> for the configurations that ship.</p>
</section>
```

## From install to a moving robot

A fabric is a second-order controller: from the current joint position and
velocity it returns an acceleration that pulls the robot toward its targets
while it stays clear of obstacles and inside its joint limits. Fabrics builds
one for each packaged robot from a configuration file and evaluates a whole
batch of robots in one call.

::::{grid} 1 1 3 3
:gutter: 3
:class-container: dex-start-path

:::{grid-item-card} 01 · Install
:link: installation
:link-type: doc

Install the library in a CUDA Python environment, or inside the Dex
workspace.
+++
Install and verify →
:::

:::{grid-item-card} 02 · Run
:link: quickstart
:link-type: doc

Drive a batch of Franka arms to a joint target on the CPU, without a
simulator.
+++
Run your first fabric →
:::

:::{grid-item-card} 03 · Watch
:link: isaac-lab
:link-type: doc

Run the packaged example in Isaac Lab and switch between the action modes.
+++
Isaac Lab examples →
:::
::::

After [installation](installation.md), run this from the **Fabrics checkout**:

```bash
python docs/manual/examples/first_fabric.py
```

**Your first result:** four Franka arms converge to a joint target while the
fabric keeps them clear of the table in their world. The
[quickstart](quickstart.md) walks through each line and what it prints.

## Choose what to do next

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Understand the controller
:link: concepts
:link-type: doc

Task maps, fabric terms, energies and the integrator: how one `GlobalFabric`
is assembled and stepped.
+++
Concepts →
:::

:::{grid-item-card} Pick a robot and a world
:link: robots
:link-type: doc

The five packaged robot configurations, their body parts and the collision
worlds that ship with them.
+++
Robots and worlds →
:::

:::{grid-item-card} Prepare a new robot
:link: palm-control-frames
:link-type: doc

Generate palm control frames and collision spheres, then build the robot's
USD layers.
+++
Asset tooling →
:::

:::{grid-item-card} Work on Fabrics
:link: development
:link-type: doc

Run the unit suite, the opt-in simulator checks and this manual's build.
+++
Development →
:::
::::

## Find your way around

```{rst-class} dex-doc-section
```

### Get started

Install the library and run a fabric.

- [Installation](installation.md)
- [Run your first fabric](quickstart.md)
- [Isaac Lab examples](isaac-lab.md)

```{rst-class} dex-doc-section
```

### Concepts

Understand how a fabric is built and evaluated.

- [How a fabric works](concepts.md)
- [Robots and worlds](robots.md)

```{rst-class} dex-doc-section
```

### Asset tooling

Fetch, change and regenerate the robot assets a fabric reads.

- [Asset trees](asset-trees.md)
- [Palm control frames](palm-control-frames.md)
- [Collision spheres](collision-spheres.md)
- [Robot USD assets](robot-assets.md)

```{rst-class} dex-doc-section
```

### Reference

Find exact commands and the development workflow.

- [Cheat sheet](cheat-sheet.md)
- [Development and tests](development.md)

```{toctree}
:hidden:
:caption: Get started

installation
quickstart
isaac-lab
```

```{toctree}
:hidden:
:caption: Concepts

concepts
robots
```

```{toctree}
:hidden:
:caption: Asset tooling

asset-trees
palm-control-frames
collision-spheres
robot-assets
```

```{toctree}
:hidden:
:caption: Reference

cheat-sheet
development
```
