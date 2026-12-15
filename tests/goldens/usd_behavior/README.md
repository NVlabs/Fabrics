# URDF reference behavior

These arrays were recorded from the URDF runtime at `323b33867bd8ef004d38eb8a28548423c0c43de7`,
before the USD migration. The tests evaluate the USD runtime against that independent reference;
they never regenerate their expected output. Rizon includes the new hand, adapter, and wrist camera
from that source revision.

Every robot was recorded at the manifest-wide revision under its current self-collision policy.
The comparison fixes the fabric policy to what the reference was recorded with (constraints
empty).

The four supported families (Franka, Kuka Allegro, Droid, and Rizon Sharpa) cover:

- Public joint order, collision frames and radii, and arm names.
- Complete fabric metrics and forces at three deterministic, batched states, including nonzero
  velocities; every collision point and palm pose is compared.
- Twelve integration steps with live state feedback and changing joint targets, in eager execution
  and CUDA graph replay. Inputs change after capture to detect stale buffers.
- Negative controls that verify each output comparison rejects a missing result.

The probes use CPU seed 478, two environments, and a 1/60 s step. No viewer or physics simulation is
needed. Constraints are explicitly disabled to isolate kinematic fabric behavior (the manifest's
`momentum: false` field records that the references were taken without the since-removed momentum
term). These references do not claim contact-physics equivalence.

Geometry uses `atol=rtol=2e-5`. Metric and trajectory entries use `atol=2e-4, rtol=5e-4`.
Force differences are bounded per state and environment by both their L2 norm and largest absolute
component, each with `2e-4 + 5e-4 * reference_norm`. Forward finite differences amplify frame
roundoff near cancelling force components, so component-relative errors are not a useful budget
there. Existing parser/behavior golden tolerances are unchanged.

Run with the supported Warp/PyTorch CUDA environment:

```bash
PYTHONPATH=src:. pytest tests/usd_behavior_goldens_test.py
```

Reference updates require review of the intended behavior change. To regenerate, check out the
approved URDF source revision in a separate worktree and run this generator with that source first
on `PYTHONPATH` and the tests from this checkout second:

```bash
cd /path/to/urdf-reference
PYTHONPATH=/path/to/urdf-reference/src:/path/to/usd-checkout \
  python /path/to/usd-checkout/tests/goldens/generate_usd_behavior_goldens.py \
  --device cuda:0 --output /path/to/usd-checkout/tests/goldens/usd_behavior
```

The generator rejects USD inputs, records the reference Git revision in `manifest.json` and
writes the whole set.
Do not update references or increase tolerances to accept an optimization or parser regression.
