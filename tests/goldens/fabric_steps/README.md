# Fabric step references

These are full, unrounded float32 inputs and outputs from the approved numerical baseline
revision recorded in each backend's `metadata.json`. The `.npz` files contain no
pickle data.
They complement the behavior goldens, which store summary statistics and a
few sampled elements.

Coverage includes Franka, Kuka–Allegro, Droid, and Rizon–Sharpa;
all four action modes; home, moving, and near-limit joint states; a box obstacle
and self-collision avoidance. Each probe uses four environments. Tests compare
every element of the root metric, force, inverse metric, and integrated joint
position, velocity, and acceleration. A CUDA GPU with PyTorch and Warp is
required; Isaac Sim is not required.

Schema version 2 also stores outputs from the full-robot
`graph_capturable=False` path under `differentiable.<mode>.<probe>.<output>`.
The original `<mode>.<probe>.<output>` keys cover the graph-capturable path,
which tests execute both eagerly and through CUDA capture. All three execution
paths use the same saved input bits and explicit numerical tolerances.

`baseline/newton/` is the active baseline. Before the runtime refresh below, the Franka,
Kuka-Allegro, Droid and Rizon archives were
the `f3864ce54924ebf61344ce3902785deae8b6e9fc` references, so those four robots were regressed against
their original recorded arrays on bit-identical saved inputs (the generator itself is not bitwise
repeatable; see the tolerances below). Before that runtime refresh, `metadata.json` already
recorded a later `reference_revision` without changing these four archives.
The merged USD fixtures remain unchanged in `usd/newton/`. No tolerances changed.

**Runtime refresh (Isaac Lab 3.0.0 workspace).** All four archives were regenerated from
`fd0d4daa99e344216f82b78ab5f6f91569ba3a53` with its recorded source fingerprint on the same RTX 6000 Ada, under
PyTorch 2.11.0+cu130 and Newton 1.6.1 (previously 2.12.0+cu130 and 1.6.0; Warp 1.17.0 and CUDA 13.0 unchanged). No
source, saved input or tolerance changed. Against the replaced set, the largest element change is at most
9.2e-6 of its array's largest magnitude across these four robots.

`usd/newton/` contains the approved analytic-curvature baseline. The metadata
records its base revision and a SHA-256 fingerprint of the source tree, including
the uncommitted curvature correction. This replaces the finite-difference
baseline from `e381185d17ca82e785aeb7bfd2367449c4640736`: moving-state forces
and integrated outputs change because direct `Jdot qdot` avoids float32
finite-difference cancellation. Independent float64 value and gradient tests in
`robot_curvature_test.py` validate the calculation; refreshing these fixtures
accepts that numerical change rather than proving equivalence to the old controller.

The original URDF-era `newton/` and `warp_sim/` directories and the separate
`usd_behavior/` URDF migration references remain unchanged. This refresh changes
no assets, helper masses, damping, or comparison tolerances. Downstream rollout
and hardware behavior are not validated by these fixtures.
The four-robot coverage is fixed independently of additional robot configurations.
The runtime versions and GPU used to generate each set are recorded in its metadata.
Before comparing saved outputs, tests require matching GPU model and compute
capability, PyTorch, CUDA, Warp, Newton (when active), backend, and reference
schema. A mismatch fails with regeneration instructions; it is not skipped or
marked as an expected failure. Live replay and FK checks can still run on other
runtimes because their oracles are evaluated in the same process.

Run the numerical regression and live CUDA replay checks:

```bash
PYTHONPATH="$PWD/src:$PWD" python -m pytest tests/fabric_steps_test.py \
  tests/fabric_step_assertions_test.py tests/fabric_optimization_regressions_test.py \
  tests/fk_sharing_gradients_test.py tests/fabric_reference_runtime_test.py -q
```

Additional regressions cover independent fabrics replaying on separate CUDA
streams, repeated FK failures, inference tensors, leaving inference mode,
input gradients through nonlinear taskmaps, and negative or repeated slice
indices. FK storage is shared within one fabric; separate fabrics own separate
buffers. These checks use the same committed references without regenerating them.
Differentiable FK calls own their workspace and adjoints for the lifetime of their graph. Analytic
planar-arm tests cover sibling maps, repeated forwards, shared inputs, repeated
backward calls, caller-supplied mimic expansions, and retained reference transforms.
Workspaces share the already-built robot model and allocate fresh zeroed mutable
buffers. Tests forbid URDF parsing or model finalization during differentiable
calls and verify storage remains alive for retained graphs, then is released
when those graphs are discarded.
Parameter-training regressions retain multiple forward passes with observations
that do not require gradients.

The shared-kinematics and raw-Warp-write tests always require bitwise equality.
The full-step comparisons normally use explicit float32 tolerances because
fused matrix operations change summation order. Position uses `rtol=atol=2e-6`;
the other outputs use `rtol=5e-4`. Absolute tolerances are `2e-5` for velocity and
`2e-4` for the remaining outputs.

The returned force is reconstructed as `-M @ qdd` after acceleration limiting.
Large products can cancel to a small force. The comparison
therefore also allows the float32 dot-product roundoff bound
`2 * gamma_n * sum(abs(M * qdd))` per component, where
`gamma_n = n * eps / (1 - n * eps)`. The bound is evaluated in float64.
The metric, inverse, acceleration, position, and velocity must independently
meet their stated tolerances. Passing numerical checks does not establish
bitwise identity.

Request a strict audit against the original output bits with:

```bash
FABRICS_SIM_TEST_BITWISE=1 PYTHONPATH="$PWD/src:$PWD" \
  python -m pytest tests/fabric_steps_test.py -q -k matches_unoptimized_golden
```

This audit fails on any differing float32 bit pattern, including signed zero,
and reports the differing-element count and maximum absolute error. It does
not mark mismatches as expected failures or increase tolerances. Bitwise
reproduction also depends on the GPU and numerical-library versions recorded
in the metadata. Refreshing the fixtures does not establish bitwise agreement
between eager, captured, and differentiable execution paths.

References must be generated from the explicitly approved source baseline, with
that checkout first on `PYTHONPATH`. For this baseline, use the revision and
source fingerprint from `baseline/newton/metadata.json`:

```bash
PYTHONPATH="/path/to/approved-checkout/src:$PWD" \
  python tests/goldens/generate_fabric_step_goldens.py \
    --reference-revision <reference_revision> \
    --reference-source-sha256 <reference_source_sha256> \
    --output-dir /tmp/fabric-step-references
FABRICS_SIM_TEST_GOLDENS=/tmp/fabric-step-references PYTHONPATH="$PWD/src:$PWD" \
  python -m pytest tests/fabric_steps_test.py -q
```

The generator verifies the imported package's Git revision and source fingerprint.
Without an explicit fingerprint it requires clean tracked source and no untracked
source files. The fingerprint hashes sorted Git-listed source paths and their
contents, including untracked nonignored files. Runtime overrides must match both
the committed baseline revision and its fingerprint, as well as runtime metadata.
Tests load saved input arrays and never regenerate expected values automatically.
Future optimizations must retain this approved baseline; a fixture update is an
explicit numerical behavior change, not a way to hide a regression.
