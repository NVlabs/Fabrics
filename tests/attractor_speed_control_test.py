"""Velocity cap on the forcing Attractor.

The cap is enforced by projection: the velocity the term is about to command,
``xd + xdd*dt``, is clamped onto the cap and the acceleration backed out from
the trimmed excess. Acting before the step rather than opposing the drive after
it is what lets the cap hold at any drive magnitude. The effective cap is

    velocity_max (YAML) * speed_scale * decimation_scale

recomputed from an immutable base every eval. ``speed_scale`` is absolute
(set_speed_scale replaces it, and accepts a per-environment tensor for domain
randomization); ``decimation_scale`` is multiplicative (rescale_velocity_max
composes). The forcing Attractor also validates its speed-control keys at
construction (fail loud).
"""
import pytest
import torch

from fabrics_sim.fabric_terms.attractor import Attractor

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fabric terms run on a CUDA device")

DEVICE = "cuda:0"

# Integration step the bare terms below are evaluated at. Small enough that the
# projection's one-step lookahead is negligible next to the cap, so the cap and
# scale assertions here read in continuous terms; the behaviour at a realistic
# step is covered separately at the bottom of the file.
_DT = 1e-5


def _params(**overrides):
    """A complete forcing-attractor param block, tweakable per test."""
    p = dict(
        min_isotropic_mass=1., max_isotropic_mass=1.,
        mass_sharpness=10., mass_switch_offset=0.5,
        conical_sharpness=50., conical_gain=10.,
        damping=5., damping_sharpness=10., damping_radius=0.2,
        toggle=1.,
        speed_control=True, velocity_max=1.0, speed_scale=1.0,
    )
    p.update(overrides)
    return p


# x far from the target: conical force saturates, the existing near-goal damper
# is off, and the isotropic mass is min (=1 here) so M = I and force = -xdd.
_X = torch.tensor([[10., 10.]], device=DEVICE)
_TARGET = torch.zeros(1, 2, device=DEVICE)


def _eval(att, xd, x=_X, target=_TARGET, timestep=_DT):
    """Run one metric+force eval, returning the root force.

    Pushes the integration step down the way the owning fabric does when it adds
    the term, so a bare Attractor can be evaluated in isolation.
    """
    att.set_timestep(timestep)
    att.metric_eval(x, xd, target)
    att.force_eval(x, xd, target)
    return att.force


def _force(params, xd):
    """Run one eval of a fresh forcing Attractor at the fixed far-field state."""
    return _eval(Attractor(True, params, DEVICE, graph_capturable=False), xd)


def test_scalar_velocity_max_broadcasts():
    """A scalar velocity_max caps every coordinate."""
    xd = torch.tensor([[2.0, 2.0]], device=DEVICE)
    diff = (_force(_params(velocity_max=1.0), xd)
            - _force(_params(speed_control=False), xd))[0]
    assert diff[0].item() > 1.0 and diff[1].item() > 1.0


def test_list_velocity_max_per_coordinate():
    """A list velocity_max caps each coordinate independently."""
    xd = torch.tensor([[2.0, 2.0]], device=DEVICE)
    diff = (_force(_params(velocity_max=[1.0, 5.0]), xd)
            - _force(_params(speed_control=False), xd))[0]
    assert diff[0].item() > 1.0        # cap 1.0 -> damped
    assert abs(diff[1].item()) < 1e-4  # cap 5.0 -> not damped


def test_disabled_speed_control_adds_nothing():
    """speed_control: False must not perturb the attractor — checked against an
    enabled attractor that does, so an inverted guard would be caught."""
    xd = torch.tensor([[2.0, 2.0]], device=DEVICE)
    f_off = _force(_params(speed_control=False), xd)
    # A cap far above the speed leaves the enabled path numerically inert...
    f_on_inert = _force(_params(speed_control=True, velocity_max=1e4), xd)
    assert torch.allclose(f_off, f_on_inert, atol=1e-4)
    # ...while a cap below it must visibly diverge, so the comparison above is
    # not vacuously true.
    f_on_active = _force(_params(speed_control=True, velocity_max=1.0), xd)
    assert (f_on_active - f_off).abs().max().item() > 1.0


def test_velocity_max_length_mismatch_fails_loud():
    xd = torch.tensor([[2.0, 2.0]], device=DEVICE)
    with pytest.raises(ValueError, match="velocity_max has 1 entries"):
        _force(_params(velocity_max=[1.0]), xd)


def test_velocity_max_nonpositive_fails_loud():
    xd = torch.tensor([[2.0, 2.0]], device=DEVICE)
    with pytest.raises(ValueError, match="must be positive"):
        _force(_params(velocity_max=[1.0, 0.0]), xd)


def test_forcing_attractor_requires_speed_control_key():
    """A forcing attractor missing the speed_control flag fails at construction."""
    p = _params()
    del p['speed_control']
    with pytest.raises(ValueError, match="must declare a 'speed_control'"):
        Attractor(True, p, DEVICE, graph_capturable=False)


def test_speed_control_enabled_requires_velocity_fields():
    """speed_control: True without the velocity-limit fields fails loud."""
    p = _params()
    del p['velocity_max']
    with pytest.raises(ValueError, match="missing required 'velocity_max'"):
        Attractor(True, p, DEVICE, graph_capturable=False)

    # speed_scale is required too, so every enabled attractor states its
    # derating outright rather than silently inheriting 1.0.
    p = _params()
    del p['speed_scale']
    with pytest.raises(ValueError, match="missing required 'speed_scale'"):
        Attractor(True, p, DEVICE, graph_capturable=False)


def test_geometric_attractor_does_not_require_speed_control():
    """A geometric (non-forcing) attractor needs no speed-control keys."""
    p = _params()
    for key in ('speed_control', 'velocity_max', 'speed_scale'):
        del p[key]
    Attractor(False, p, DEVICE, graph_capturable=False)  # must not raise


# --- rescale_velocity_max: multiplicative, per-attractor, drift-free ---------

def test_rescale_velocity_max_before_build():
    """Rescaling before the first eval still lands in the materialized cap."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.rescale_velocity_max(2)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    assert abs(att.effective_velocity_max[0, 0].item() - 1.0) < 1e-6


def test_rescale_velocity_max_after_build():
    """Rescaling after the buffers exist halves the effective cap in place."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    _eval(att, torch.tensor([[1.5, 1.5]], device=DEVICE))
    assert abs(att.effective_velocity_max[0, 0].item() - 2.0) < 1e-6
    att.rescale_velocity_max(2)
    assert abs(att.effective_velocity_max[0, 0].item() - 1.0) < 1e-6


def test_rescale_velocity_max_is_multiplicative():
    """Repeated calls compose — the contract a caller relies on to retarget the
    cap by passing a ratio (e.g. an ADR schedule tracking its own factor)."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    att.rescale_velocity_max(2)
    att.rescale_velocity_max(2)
    assert abs(att.effective_velocity_max[0, 0].item() - 0.5) < 1e-6
    att.rescale_velocity_max(0.25)  # ratio back up
    assert abs(att.effective_velocity_max[0, 0].item() - 2.0) < 1e-6


def test_rescale_round_trips_do_not_drift():
    """The cap is recomputed from an immutable base, so many round trips return
    to the original value instead of accumulating rounding."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    for _ in range(200):
        att.rescale_velocity_max(3.7)
        att.rescale_velocity_max(1. / 3.7)
    assert abs(att.effective_velocity_max[0, 0].item() - 2.0) < 1e-4


def test_rescale_velocity_max_rejects_nonpositive():
    att = Attractor(True, _params(), DEVICE, graph_capturable=False)
    with pytest.raises(ValueError, match="must be positive"):
        att.rescale_velocity_max(0)


def test_rescale_does_not_compound_across_shared_params():
    """Two attractors built from ONE params dict (how a robot's left/right arms
    share a YAML block) must not scale each other. Mutating params here divided
    the shared cap once per attractor, i.e. by D**2."""
    shared = _params(velocity_max=2.0)
    left = Attractor(True, shared, DEVICE, graph_capturable=False)
    right = Attractor(True, shared, DEVICE, graph_capturable=False)
    xd = torch.tensor([[0.1, 0.1]], device=DEVICE)
    _eval(left, xd)
    _eval(right, xd)
    left.rescale_velocity_max(2)
    right.rescale_velocity_max(2)
    assert abs(left.effective_velocity_max[0, 0].item() - 1.0) < 1e-6
    assert abs(right.effective_velocity_max[0, 0].item() - 1.0) < 1e-6


# --- speed_scale: absolute, per-env, does not compound -----------------------

def test_speed_scale_yaml_default_lowers_cap():
    """The YAML speed_scale derates velocity_max for a standalone run."""
    att = Attractor(True, _params(velocity_max=[1.0, 5.0], speed_scale=0.5),
                    DEVICE, graph_capturable=False)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    assert abs(att.effective_velocity_max[0, 0].item() - 0.5) < 1e-6
    assert abs(att.effective_velocity_max[0, 1].item() - 2.5) < 1e-6


def test_speed_scale_one_leaves_cap_underated():
    att = Attractor(True, _params(velocity_max=3.0, speed_scale=1.0), DEVICE,
                    graph_capturable=False)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    assert abs(att.effective_velocity_max[0, 0].item() - 3.0) < 1e-6


def test_set_speed_scale_replaces_yaml_default():
    """set_speed_scale is absolute: it overrides the YAML value rather than
    multiplying with it, so a consumer's schedule owns the whole factor."""
    att = Attractor(True, _params(velocity_max=2.0, speed_scale=0.5),
                    DEVICE, graph_capturable=False)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    assert abs(att.effective_velocity_max[0, 0].item() - 1.0) < 1e-6  # 2.0 * 0.5
    att.set_speed_scale(0.5)
    # 2.0 * 0.5, NOT 2.0 * 0.5 * 0.5 — no compounding with the YAML default.
    assert abs(att.effective_velocity_max[0, 0].item() - 1.0) < 1e-6
    att.set_speed_scale(1.0)
    assert abs(att.effective_velocity_max[0, 0].item() - 2.0) < 1e-6


def test_set_speed_scale_before_build():
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.set_speed_scale(0.25)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    assert abs(att.effective_velocity_max[0, 0].item() - 0.5) < 1e-6


def test_set_speed_scale_composes_with_decimation():
    """speed_scale and the decimation rescale are independent factors."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.rescale_velocity_max(2)
    att.set_speed_scale(0.5)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    assert abs(att.effective_velocity_max[0, 0].item() - 0.5) < 1e-6  # 2.0 / 2 * 0.5


def test_per_env_speed_scale_randomization():
    """A per-environment tensor caps each env independently — the hook domain
    randomization uses."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    x = torch.full((4, 2), 10., device=DEVICE)
    target = torch.zeros(4, 2, device=DEVICE)
    _eval(att, torch.full((4, 2), 0.1, device=DEVICE), x, target)
    att.set_speed_scale(torch.tensor([1.0, 0.75, 0.5, 0.25], device=DEVICE))
    caps = att.effective_velocity_max[:, 0]
    assert torch.allclose(caps, torch.tensor([2.0, 1.5, 1.0, 0.5], device=DEVICE),
                          atol=1e-6)


def test_per_env_speed_scale_damps_per_env():
    """The per-env cap actually binds the motion, not just the reported cap."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    x = torch.full((2, 2), 10., device=DEVICE)
    target = torch.zeros(2, 2, device=DEVICE)
    xd = torch.full((2, 2), 1.5, device=DEVICE)  # under cap 2.0, over cap 0.5
    baseline = _eval(att, xd, x, target).clone()
    att.set_speed_scale(torch.tensor([1.0, 0.25], device=DEVICE))
    scaled = _eval(att, xd, x, target)
    assert torch.allclose(scaled[0], baseline[0], atol=1e-4)   # env0 unchanged
    assert (scaled[1] - baseline[1]).abs().max().item() > 1.0  # env1 now damped


def test_per_env_speed_scale_rejects_wrong_batch():
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    with pytest.raises(ValueError, match="batched over 1 environments"):
        att.set_speed_scale(torch.tensor([1.0, 0.5], device=DEVICE))


def test_per_env_speed_scale_before_build_is_applied_at_build():
    """A per-env tensor given before the first force eval is held and applied
    when the batch is built, so a caller need not special-case its first step."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    scale = torch.tensor([1.0, 0.5, 0.25], device=DEVICE)
    att.set_speed_scale(scale)
    scale.fill_(1.0)  # the term must not alias the caller's buffer
    x = torch.full((3, 2), 10., device=DEVICE)
    target = torch.zeros(3, 2, device=DEVICE)
    _eval(att, torch.full((3, 2), 0.1, device=DEVICE), x, target)
    caps = att.effective_velocity_max[:, 0]
    assert torch.allclose(caps, torch.tensor([2.0, 1.0, 0.5], device=DEVICE),
                          atol=1e-6)


def test_per_env_speed_scale_before_build_accepts_column_and_cpu():
    """(B, 1) and host tensors are normalized onto the term's device."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.set_speed_scale(torch.tensor([[1.0], [0.5]], dtype=torch.float64))
    x = torch.full((2, 2), 10., device=DEVICE)
    target = torch.zeros(2, 2, device=DEVICE)
    _eval(att, torch.full((2, 2), 0.1, device=DEVICE), x, target)
    assert att.effective_velocity_max.device.type == "cuda"
    assert torch.allclose(att.effective_velocity_max[:, 0],
                          torch.tensor([2.0, 1.0], device=DEVICE), atol=1e-6)


def test_per_env_speed_scale_before_build_wrong_batch_fails_at_build():
    """A pending tensor whose length does not match the batch fails on the
    first force eval rather than silently capping the wrong environments."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.set_speed_scale(torch.tensor([1.0, 0.5], device=DEVICE))
    with pytest.raises(ValueError, match="pending speed_scale has 2 entries"):
        _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))


def test_per_env_speed_scale_wrong_batch_at_build_leaves_term_rebuildable():
    """A rejected pending tensor must not half-build the term: the length check
    runs before the base cap is installed, so after the ValueError a corrected
    scale (float or tensor) builds normally on the next force eval instead of
    failing inside effective_velocity_max."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.set_speed_scale(torch.tensor([1.0, 0.5], device=DEVICE))
    xd = torch.tensor([[0.1, 0.1]], device=DEVICE)
    with pytest.raises(ValueError, match="pending speed_scale has 2 entries"):
        _eval(att, xd)
    assert att._velocity_max_base is None
    att.set_speed_scale(0.5)
    _eval(att, xd)
    assert torch.allclose(att.effective_velocity_max,
                          torch.full((1, 2), 1.0, device=DEVICE), atol=1e-6)


def test_per_env_speed_scale_before_build_out_of_range_fails_loud():
    """The range check runs at set time even when the tensor is only pending."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    with pytest.raises(ValueError, match="must be in"):
        att.set_speed_scale(torch.tensor([1.0, 0.0], device=DEVICE))


def test_per_env_speed_scale_rejects_scalar_tensor():
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    with pytest.raises(ValueError, match="per-environment"):
        att.set_speed_scale(torch.tensor(0.5, device=DEVICE))


def test_per_env_speed_scale_rejects_multi_column_tensor():
    """A (B, k>1) tensor is not one entry per environment: the documented
    ValueError names speed_scale and the accepted shapes, pending and built,
    instead of a reshape error from inside the term. A (B, 1, 1) tensor has
    B elements but is not an accepted shape either; it is refused the same
    way rather than reshaped into place."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    with pytest.raises(ValueError, match=r"per-environment.*\(3, 7\)"):
        att.set_speed_scale(torch.rand(3, 7, device=DEVICE))
    with pytest.raises(ValueError, match=r"per-environment.*\(3, 1, 1\)"):
        att.set_speed_scale(torch.full((3, 1, 1), 0.5, device=DEVICE))
    x = torch.full((3, 2), 10., device=DEVICE)
    target = torch.zeros(3, 2, device=DEVICE)
    _eval(att, torch.full((3, 2), 0.1, device=DEVICE), x, target)
    with pytest.raises(ValueError, match=r"per-environment.*\(3, 7\)"):
        att.set_speed_scale(torch.rand(3, 7, device=DEVICE))
    with pytest.raises(ValueError, match=r"per-environment.*\(3, 1, 1\)"):
        att.set_speed_scale(torch.full((3, 1, 1), 0.5, device=DEVICE))
    # The accepted column form still lands.
    att.set_speed_scale(torch.full((3, 1), 0.5, device=DEVICE))
    assert torch.allclose(att.effective_velocity_max[:, 0],
                          torch.full((3,), 1.0, device=DEVICE), atol=1e-6)


def test_per_env_speed_scale_rejects_nan():
    """NaN compares False against both bounds, so a below-or-above check would
    let it through to the cap; the fused inside-the-interval check rejects it,
    pending and built."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    with pytest.raises(ValueError, match="must be in"):
        att.set_speed_scale(torch.tensor([1.0, float("nan")], device=DEVICE))
    x = torch.full((2, 2), 10., device=DEVICE)
    target = torch.zeros(2, 2, device=DEVICE)
    _eval(att, torch.full((2, 2), 0.1, device=DEVICE), x, target)
    with pytest.raises(ValueError, match="must be in"):
        att.set_speed_scale(torch.tensor([float("nan"), 0.5], device=DEVICE))
    assert torch.isfinite(att.effective_velocity_max).all()


def test_set_speed_scale_validate_false_skips_tensor_range_check():
    """validate=False trusts the caller's interval: an out-of-range entry is
    applied unchecked (no device-to-host sync), both pending and built."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.set_speed_scale(torch.tensor([1.0, 2.0], device=DEVICE), validate=False)
    x = torch.full((2, 2), 10., device=DEVICE)
    target = torch.zeros(2, 2, device=DEVICE)
    _eval(att, torch.full((2, 2), 0.1, device=DEVICE), x, target)
    assert torch.allclose(att.effective_velocity_max[:, 0],
                          torch.tensor([2.0, 4.0], device=DEVICE), atol=1e-6)
    att.set_speed_scale(torch.tensor([3.0, 0.5], device=DEVICE), validate=False)
    assert torch.allclose(att.effective_velocity_max[:, 0],
                          torch.tensor([6.0, 1.0], device=DEVICE), atol=1e-6)
    # The float path is host-side and stays checked regardless.
    with pytest.raises(ValueError, match="speed_scale must be in"):
        att.set_speed_scale(1.5, validate=False)


class _sync_forbidden:
    """Turn any device-to-host synchronization inside the block into an error.

    torch.cuda.set_sync_debug_mode("error") makes every synchronizing CUDA
    call (``.item()``, ``bool(tensor)``, ``.cpu()`` on a device tensor, a
    non-blocking-less copy) raise RuntimeError, which is exactly the property
    ``validate=False`` exists for. Restored on exit, including on error.
    """

    def __enter__(self):
        self._prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        return self

    def __exit__(self, *exc):
        torch.cuda.set_sync_debug_mode(self._prev)
        return False


def test_set_speed_scale_validate_false_is_sync_free():
    """The contract validate=False exists for: the per-env push performs no
    device-to-host sync, pending and built, while validate=True does (so the
    test cannot pass vacuously)."""
    att = Attractor(True, _params(velocity_max=2.0), DEVICE, graph_capturable=False)
    scale = torch.tensor([0.5, 0.25], device=DEVICE)
    with _sync_forbidden():
        att.set_speed_scale(scale, validate=False)           # pending path
    x = torch.full((2, 2), 10., device=DEVICE)
    target = torch.zeros(2, 2, device=DEVICE)
    _eval(att, torch.full((2, 2), 0.1, device=DEVICE), x, target)
    with _sync_forbidden():
        att.set_speed_scale(scale, validate=False)           # built path
    assert torch.allclose(att.effective_velocity_max[:, 0],
                          torch.tensor([1.0, 0.5], device=DEVICE), atol=1e-6)
    with _sync_forbidden(), pytest.raises(RuntimeError):
        att.set_speed_scale(scale, validate=True)            # the one fused read-back


def test_globalfabric_set_speed_scale_validate_false_is_sync_free():
    """The fabric-level push the adapter makes every eager tick stays sync-free
    end to end (name check, length check, fan-out to every attractor); with
    validate=True the fabric's single range check is the only sync."""
    fab = _global_fabric("kuka_allegro.yaml", batch_size=2)
    _step_once(fab)
    names = fab.speed_controlled_taskmaps()
    scale = torch.tensor([0.5, 0.25], device=DEVICE)
    with _sync_forbidden():
        fab.set_speed_scale(scale, names, validate=False)
    for name in names:
        for term in fab.taskmap_containers[name].fabric_terms():
            if term.has_speed_control:
                assert torch.allclose(term._speed_scale.reshape(2), scale)
    with _sync_forbidden(), pytest.raises(RuntimeError):
        fab.set_speed_scale(scale, names, validate=True)


def test_speed_scale_out_of_range_fails_loud():
    with pytest.raises(ValueError, match="speed_scale must be in"):
        Attractor(True, _params(speed_scale=1.5), DEVICE, graph_capturable=False)
    with pytest.raises(ValueError, match="speed_scale must be in"):
        Attractor(True, _params(speed_scale=0.0), DEVICE, graph_capturable=False)

    att = Attractor(True, _params(), DEVICE, graph_capturable=False)
    with pytest.raises(ValueError, match="speed_scale must be in"):
        att.set_speed_scale(1.5)
    _eval(att, torch.tensor([[0.1, 0.1]], device=DEVICE))
    with pytest.raises(ValueError, match="must be in"):
        att.set_speed_scale(torch.tensor([2.0], device=DEVICE))


# --- grouped_l2 mode: cap each length-group_dim point's L2 speed -------------

# Two stacked xyz points, far field so the conical force saturates and M = I.
_X6 = torch.full((1, 6), 10., device=DEVICE)
_TARGET6 = torch.zeros(1, 6, device=DEVICE)


def _force6(params, xd, timestep=_DT):
    att = Attractor(True, params, DEVICE, graph_capturable=False)
    return _eval(att, xd, _X6, _TARGET6, timestep=timestep)


def _grouped(**overrides):
    return _params(speed_control_mode='grouped_l2', speed_control_group_dim=3,
                   **overrides)


def test_grouped_l2_caps_point_speed_below_per_axis_cap():
    """A point moving diagonally can exceed its L2 cap while every axis stays
    under the same per-coordinate cap: grouped_l2 damps it, per_coordinate does not."""
    xd = torch.tensor([[0.7, 0.7, 0.7, 0., 0., 0.]], device=DEVICE)  # L2 = 1.21 > 1
    base = _force6(_params(speed_control=False), xd)
    grouped = _force6(_grouped(velocity_max=1.0), xd)
    per_coord = _force6(_params(velocity_max=1.0), xd)  # per_coordinate default
    assert torch.norm(grouped - base).item() > 1.0     # point over L2 cap -> damped
    assert torch.norm(per_coord - base).item() < 1e-3  # each axis under cap -> not damped


def test_grouped_l2_clamps_only_the_over_cap_group():
    """An over-cap group is projected back onto its cap; a group whose requested
    step still fits is left exactly as the unconstrained attractor commanded."""
    timestep = 1. / 60.
    xd = torch.tensor([[2.0, 0., 0., 0.3, 0., 0.]], device=DEVICE)  # L2: 2 > 1, 0.3 < 1
    force = _force6(_grouped(velocity_max=1.0), xd, timestep=timestep)
    uncapped = _force6(_params(speed_control=False), xd, timestep=timestep)

    # M = I here, so the commanded acceleration is -force.
    next_velocity = xd - timestep * force
    assert abs(next_velocity[0, :3].norm().item() - 1.0) < 1e-5, next_velocity
    # The second group never left its cap, so nothing was subtracted from it.
    assert torch.equal(force[0, 3:], uncapped[0, 3:]), (force, uncapped)



def test_grouped_l2_per_group_velocity_max_list():
    """A list velocity_max assigns one cap per group."""
    xd = torch.tensor([[2.0, 0., 0., 2.0, 0., 0.]], device=DEVICE)
    diff = (_force6(_grouped(velocity_max=[1.0, 5.0]), xd)
            - _force6(_params(speed_control=False), xd))[0]
    assert diff[0].item() > 1.0                # group0 cap 1.0 -> damped
    assert torch.norm(diff[3:]).item() < 1e-4  # group1 cap 5.0 -> not damped


def test_grouped_l2_rescale_and_speed_scale():
    """Decimation rescale and speed_scale both reach the (B, num_groups, 1) cap."""
    att = Attractor(True, _grouped(velocity_max=2.0), DEVICE, graph_capturable=False)
    _eval(att, torch.tensor([[1.0, 0., 0., 1.0, 0., 0.]], device=DEVICE),
          _X6, _TARGET6)
    assert abs(att.effective_velocity_max.flatten()[0].item() - 2.0) < 1e-6
    att.rescale_velocity_max(2)
    assert abs(att.effective_velocity_max.flatten()[0].item() - 1.0) < 1e-6
    att.set_speed_scale(0.5)
    assert abs(att.effective_velocity_max.flatten()[0].item() - 0.5) < 1e-6


def test_grouped_l2_per_env_speed_scale():
    """Per-env randomization works on the (B, num_groups, 1) grouped cap too."""
    att = Attractor(True, _grouped(velocity_max=2.0), DEVICE, graph_capturable=False)
    x = torch.full((3, 6), 10., device=DEVICE)
    target = torch.zeros(3, 6, device=DEVICE)
    _eval(att, torch.full((3, 6), 0.1, device=DEVICE), x, target)
    att.set_speed_scale(torch.tensor([1.0, 0.5, 0.25], device=DEVICE))
    caps = att.effective_velocity_max[:, 0, 0]
    assert torch.allclose(caps, torch.tensor([2.0, 1.0, 0.5], device=DEVICE),
                          atol=1e-6)


def test_grouped_l2_per_env_speed_scale_before_build():
    """A pending per-env tensor lands in the (B, num_groups, 1) grouped shape."""
    att = Attractor(True, _grouped(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.set_speed_scale(torch.tensor([1.0, 0.5, 0.25], device=DEVICE))
    x = torch.full((3, 6), 10., device=DEVICE)
    target = torch.zeros(3, 6, device=DEVICE)
    _eval(att, torch.full((3, 6), 0.1, device=DEVICE), x, target)
    assert att.effective_velocity_max.shape == (3, 2, 1)
    caps = att.effective_velocity_max[:, 0, 0]
    assert torch.allclose(caps, torch.tensor([2.0, 1.0, 0.5], device=DEVICE),
                          atol=1e-6)


def test_grouped_l2_wrong_batch_at_build_leaves_term_rebuildable():
    """Same recovery contract on the grouped cap: a wrong-length pending tensor
    fails the build without installing the base cap, and a corrected per-env
    tensor then builds and lands in the (B, num_groups, 1) shape."""
    att = Attractor(True, _grouped(velocity_max=2.0), DEVICE, graph_capturable=False)
    att.set_speed_scale(torch.tensor([1.0, 0.5], device=DEVICE))
    x = torch.full((3, 6), 10., device=DEVICE)
    target = torch.zeros(3, 6, device=DEVICE)
    xd = torch.full((3, 6), 0.1, device=DEVICE)
    with pytest.raises(ValueError, match="pending speed_scale has 2 entries"):
        _eval(att, xd, x, target)
    assert att._velocity_max_base is None
    att.set_speed_scale(torch.tensor([1.0, 0.5, 0.25], device=DEVICE))
    _eval(att, xd, x, target)
    assert att.effective_velocity_max.shape == (3, 2, 1)
    assert torch.allclose(att.effective_velocity_max[:, 0, 0],
                          torch.tensor([2.0, 1.0, 0.5], device=DEVICE), atol=1e-6)


def test_grouped_l2_requires_group_dim():
    """grouped_l2 without speed_control_group_dim fails at construction."""
    p = _params(speed_control_mode='grouped_l2')
    with pytest.raises(ValueError, match="missing required 'speed_control_group_dim'"):
        Attractor(True, p, DEVICE, graph_capturable=False)


def test_grouped_l2_dim_not_divisible_fails_loud():
    """A space not divisible by group_dim fails loud when the cap is built."""
    xd = torch.tensor([[2.0, 2.0]], device=DEVICE)  # 2-dim space, group_dim 3
    with pytest.raises(ValueError, match="not divisible"):
        _force(_grouped(), xd)


def test_grouped_l2_velocity_max_group_count_mismatch_fails_loud():
    xd = torch.tensor([[2.0, 0., 0., 2.0, 0., 0.]], device=DEVICE)
    with pytest.raises(ValueError, match="velocity_max has 3 entries"):
        _force6(_grouped(velocity_max=[1.0, 1.0, 1.0]), xd)


def test_unknown_speed_control_mode_fails_loud():
    with pytest.raises(ValueError, match="unknown speed_control_mode"):
        Attractor(True, _params(speed_control_mode='l_infinity'), DEVICE,
                  graph_capturable=False)


# --- fabric-level plumbing ---------------------------------------------------

def _global_fabric(robot_yaml, batch_size=1):
    from fabrics_sim.fabrics.global_fabric import GlobalFabric
    from fabrics_sim.utils.utils import initialize_warp
    initialize_warp("0")
    return GlobalFabric(robot_yaml, batch_size, DEVICE, 1.0 / 60.,
                        graph_capturable=False)


def _step_once(fab):
    """One natural eval, enough to materialize every attractor's cap buffers."""
    from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
    from tests.fabric_golden_utils import _make_targets

    world = WorldMeshesModel(batch_size=fab.batch_size, max_objects_per_env=1,
                             device=DEVICE, world_filename=None)
    object_ids, object_indicator, object_transforms, object_velocities = \
        world.get_object_ids()
    q = fab.default_config.clone()
    qd = torch.zeros_like(q)
    fab.set_action_mode("cspace_pos")
    fab.set_features(
        _make_targets(fab, q),
        batched_cspace_position=q.detach(),
        batched_cspace_velocity=qd.detach(),
        object_ids=object_ids,
        object_indicator=object_indicator,
        object_transforms=object_transforms,
        object_velocities=object_velocities,
        sphere_repulsion_weights=fab.create_sphere_repulsion_weights())
    fab.eval_natural(q, qd, 1.0 / 60.)


def test_globalfabric_rescale_velocity_max():
    """The fabric-level helper divides every attractor's cap (kuka_allegro)."""
    fab = _global_fabric("kuka_allegro.yaml")
    arm = fab.get_fabric_term("right_arm_cspace", "attractor")
    fab.rescale_velocity_max(2)
    _step_once(fab)
    # velocity_max[0] 1.7104 * speed_scale 0.5 / decimation 2.
    assert abs(arm.effective_velocity_max[0, 0].item() - 1.7104 * 0.5 / 2) < 1e-4


def test_globalfabric_speed_controlled_taskmaps():
    """The discovery helper lists exactly the taskmaps set_speed_scale accepts.
    An arm contributes two: its cspace attractor and its palm attractor."""
    fab = _global_fabric("kuka_allegro.yaml")
    assert set(fab.speed_controlled_taskmaps()) == {
        "right_arm_cspace", "right_hand_cspace", "right_arm_palm"}


def test_globalfabric_set_speed_scale_targets_one_taskmap():
    """The setter replaces the YAML scale on the named taskmap and leaves the
    other attractors alone, so per-attractor deratings are not flattened."""
    fab = _global_fabric("kuka_allegro.yaml")
    arm = fab.get_fabric_term("right_arm_cspace", "attractor")
    palm = fab.get_fabric_term("right_arm_palm", "attractor")
    _step_once(fab)
    palm_before = palm.effective_velocity_max[0, 0, 0].item()

    fab.set_speed_scale(1.0, "right_arm_cspace")  # replaces the YAML 0.5

    assert abs(arm.effective_velocity_max[0, 0].item() - 1.7104) < 1e-4
    assert abs(palm.effective_velocity_max[0, 0, 0].item() - palm_before) < 1e-6


def test_globalfabric_set_speed_scale_per_environment():
    """A per-environment tensor derates each env independently; a float applies
    uniformly across the batch."""
    fab = _global_fabric("kuka_allegro.yaml", batch_size=3)
    arm = fab.get_fabric_term("right_arm_cspace", "attractor")
    _step_once(fab)

    fab.set_speed_scale(torch.tensor([1.0, 0.5, 0.25], device=DEVICE),
                        "right_arm_cspace")
    caps = arm.effective_velocity_max[:, 0]
    expected = torch.tensor([1.7104, 0.8552, 0.4276], device=DEVICE)
    assert torch.allclose(caps, expected, atol=1e-4)

    fab.set_speed_scale(0.5, "right_arm_cspace")
    assert torch.allclose(arm.effective_velocity_max[:, 0],
                          torch.full((3,), 0.8552, device=DEVICE), atol=1e-4)


def test_globalfabric_set_speed_scale_per_environment_before_first_step():
    """A per-env tensor pushed before the fabric's first step — the adapter's
    first tick — is applied when the caps materialize."""
    fab = _global_fabric("kuka_allegro.yaml", batch_size=3)
    arm = fab.get_fabric_term("right_arm_cspace", "attractor")
    fab.set_speed_scale(torch.tensor([1.0, 0.5, 0.25], device=DEVICE),
                        "right_arm_cspace")
    assert arm.effective_velocity_max is None
    _step_once(fab)
    caps = arm.effective_velocity_max[:, 0]
    expected = torch.tensor([1.7104, 0.8552, 0.4276], device=DEVICE)
    assert torch.allclose(caps, expected, atol=1e-4)


def test_globalfabric_range_check_runs_once_and_rejects_nan():
    """The fabric checks a tensor's range once, before any write: an
    out-of-range or NaN entry raises from the fabric and no attractor is
    touched; a good tensor reaches every term with the per-term check off."""
    fab = _global_fabric("kuka_allegro.yaml", batch_size=2)
    _step_once(fab)
    names = fab.speed_controlled_taskmaps()
    terms = [term for name in names
             for term in fab.taskmap_containers[name].fabric_terms()
             if term.has_speed_control]
    before = [term._speed_scale.clone() for term in terms]
    for bad in ([1.0, 1.5], [float("nan"), 0.5], [0.0, 1.0]):
        with pytest.raises(ValueError, match="must be in"):
            fab.set_speed_scale(torch.tensor(bad, device=DEVICE), names)
        for term, prev in zip(terms, before):
            assert torch.equal(term._speed_scale, prev)
    calls = []
    orig = Attractor.set_speed_scale

    def spy(self, scale, validate=True):
        calls.append(validate)
        return orig(self, scale, validate=validate)

    Attractor.set_speed_scale = spy
    try:
        fab.set_speed_scale(torch.tensor([1.0, 0.5], device=DEVICE), names)
    finally:
        Attractor.set_speed_scale = orig
    assert calls and all(v is False for v in calls)
    for term in terms:
        assert torch.allclose(term._speed_scale.reshape(2),
                              torch.tensor([1.0, 0.5], device=DEVICE))


def test_globalfabric_set_speed_scale_validate_passthrough():
    """validate=False reaches every targeted attractor, cspace and grouped palm."""
    fab = _global_fabric("kuka_allegro.yaml", batch_size=2)
    _step_once(fab)
    names = fab.speed_controlled_taskmaps()
    with pytest.raises(ValueError, match="must be in"):
        fab.set_speed_scale(torch.tensor([1.0, 1.5], device=DEVICE), names)
    fab.set_speed_scale(torch.tensor([1.0, 1.5], device=DEVICE), names,
                        validate=False)
    for name in names:
        for term in fab.taskmap_containers[name].fabric_terms():
            if term.has_speed_control:
                assert torch.allclose(
                    term._speed_scale.reshape(2),
                    torch.tensor([1.0, 1.5], device=DEVICE))


def test_globalfabric_set_speed_scale_accepts_a_list():
    """Passing speed_controlled_taskmaps() back in scales every capped attractor
    — the fleet-wide case, written out rather than implied by a default."""
    fab = _global_fabric("kuka_allegro.yaml")
    arm = fab.get_fabric_term("right_arm_cspace", "attractor")
    palm = fab.get_fabric_term("right_arm_palm", "attractor")
    hand = fab.get_fabric_term("right_hand_cspace", "attractor")
    _step_once(fab)

    fab.set_speed_scale(0.5, fab.speed_controlled_taskmaps())

    assert abs(arm.effective_velocity_max[0, 0].item() - 1.7104 * 0.5) < 1e-4
    assert abs(palm.effective_velocity_max[0, 0, 0].item() - 0.5) < 1e-6
    assert abs(hand.effective_velocity_max[0, 0].item() - 5.0) < 1e-4


def test_globalfabric_set_speed_scale_accepts_a_generator():
    """A lazy iterable must not be consumed by the name check before the scale
    is applied, which would cap nothing and report no error."""
    fab = _global_fabric("kuka_allegro.yaml")
    arm = fab.get_fabric_term("right_arm_cspace", "attractor")
    _step_once(fab)

    fab.set_speed_scale(0.5, (name for name in fab.speed_controlled_taskmaps()))

    assert abs(arm.effective_velocity_max[0, 0].item() - 1.7104 * 0.5) < 1e-4


def test_globalfabric_set_speed_scale_unknown_taskmap_fails_loud():
    fab = _global_fabric("kuka_allegro.yaml")
    with pytest.raises(ValueError, match="no speed-controlled attractor"):
        fab.set_speed_scale(0.5, "right_arm_pose")
    with pytest.raises(ValueError, match="not_a_taskmap"):
        fab.set_speed_scale(0.5, "not_a_taskmap")


def test_globalfabric_set_speed_scale_rejects_bad_name_before_writing():
    """Names are validated up front, so one bad entry in a list cannot leave the
    scale applied to the attractors that preceded it."""
    fab = _global_fabric("kuka_allegro.yaml")
    arm = fab.get_fabric_term("right_arm_cspace", "attractor")
    _step_once(fab)
    before = arm.effective_velocity_max[0, 0].item()

    with pytest.raises(ValueError, match="not_a_taskmap"):
        fab.set_speed_scale(0.5, ["right_arm_cspace", "not_a_taskmap"])

    assert abs(arm.effective_velocity_max[0, 0].item() - before) < 1e-6


def test_globalfabric_set_speed_scale_rejects_wrong_batch_at_the_push():
    """The fabric knows its batch size, so a mis-sized tensor is refused at the
    push — before the first step, when no attractor is built yet — rather than
    being held as pending and failing steps later inside an attractor's build.
    No attractor keeps the rejected tensor, and the fabric still builds."""
    fab = _global_fabric("kuka_allegro.yaml", batch_size=3)
    arm = fab.get_fabric_term("right_arm_cspace", "attractor")
    with pytest.raises(ValueError, match="fabric is batched over 3 environments"):
        fab.set_speed_scale(torch.tensor([1.0, 0.5], device=DEVICE),
                            "right_arm_cspace")
    assert not torch.is_tensor(arm._pending_speed_scale)
    _step_once(fab)
    assert arm.effective_velocity_max.shape[0] == 3
    with pytest.raises(ValueError, match="fabric is batched over 3 environments"):
        fab.set_speed_scale(torch.tensor([1.0, 0.5], device=DEVICE),
                            "right_arm_cspace")


def test_set_speed_scale_on_disabled_attractor_fails_loud():
    """Silently ignoring the call would hide a misconfigured params block."""
    att = Attractor(True, _params(speed_control=False), DEVICE,
                    graph_capturable=False)
    with pytest.raises(ValueError, match="speed_control disabled"):
        att.set_speed_scale(0.5)


# --- the cap at a realistic step -------------------------------------------
#
# The projection needs the step it will be evaluated at, since it clamps the
# velocity one step ahead. A term that never received one raises rather than
# assuming a rate.


def _speed_trace(cap, conical_gain, timestep, steps, **overrides):
    """Explicit-Euler the isolated far-field attractor from rest, returning the
    per-step speed along the first coordinate. M = I, so xdd = -force."""
    att = Attractor(True, _params(velocity_max=cap, conical_gain=conical_gain,
                                  **overrides),
                    DEVICE, graph_capturable=False)
    x = torch.tensor([[50., 50.]], device=DEVICE)
    target = torch.zeros(1, 2, device=DEVICE)
    xd = torch.zeros(1, 2, device=DEVICE)
    trace = []
    for _ in range(steps):
        xd = xd - timestep * _eval(att, xd, x, target, timestep=timestep)
        trace.append(xd[0, 0].item())
    return trace


def test_cap_is_enforced_at_control_rate_when_achievable():
    """The cap holds at a realistic step, tracking it rather than overshooting.

    The clamp is applied to the velocity the step would reach, so the settled
    speed lands on the cap from below rather than converging onto it from above.
    """
    settled = abs(_speed_trace(cap=1.0, conical_gain=10.,
                               timestep=1. / 60., steps=400)[-1])
    assert 0.98 < settled < 1.10, settled


def test_speed_control_without_timestep_fails_loud():
    """A speed-controlled term that never received a timestep raises rather than
    silently picking one."""
    att = Attractor(True, _params(), DEVICE, graph_capturable=False)
    att.metric_eval(_X, torch.tensor([[2., 2.]], device=DEVICE), _TARGET)
    with pytest.raises(ValueError, match="timestep"):
        att.force_eval(_X, torch.tensor([[2., 2.]], device=DEVICE), _TARGET)


def test_set_timestep_rejects_nonpositive():
    att = Attractor(True, _params(), DEVICE, graph_capturable=False)
    with pytest.raises(ValueError, match="positive"):
        att.set_timestep(0.)


# --- speed scale couples the drive, preserving near-goal stiffness ----------
#
# The conical drive saturates at conical_gain far from the target and acts as a
# spring of stiffness conical_gain*conical_sharpness near it. A speed scale
# derates the saturated drive so it stays proportionate to the cap it has to
# respect, and lifts the sharpness by the same factor so the near-goal spring —
# and with it the steady-state error — is untouched.


def _drive_magnitude(scale, error, conical_gain=10., conical_sharpness=50.):
    """|force| of an isolated attractor at rest, `error` away from its target.

    At rest the near-goal damper contributes nothing and the projection has no
    excess to trim, so the force is exactly the conical drive. M = I, so
    |force| = scaling.
    """
    att = Attractor(True, _params(conical_gain=conical_gain,
                                  conical_sharpness=conical_sharpness,
                                  speed_scale=scale),
                    DEVICE, graph_capturable=False)
    x = torch.tensor([[error, 0.]], device=DEVICE)
    force = _eval(att, torch.zeros(1, 2, device=DEVICE), x, _TARGET)
    return force.norm().item()


# --- projection method: bound the request, don't fight it -------------------
#
# The damper opposes the drive once the speed is already over the cap, so it can
# remove no more velocity than is present and the reachable cap is floored at
# conical_gain*dt. The projection instead clamps the velocity this term asks for
# before the step is taken, which holds the cap at any drive and leaves the drive
# untouched below it.


def _projection(**overrides):
    return Attractor(True, _params(**overrides), DEVICE, graph_capturable=False)


def test_projection_holds_cap_below_the_deadbeat_floor():
    """A drive far past conical_gain*dt — where no damper can hold the cap —
    is still held, because the request is clamped before it is integrated."""
    timestep = 1. / 60.
    att = _projection(velocity_max=0.3, conical_gain=500.)
    x = torch.tensor([[50., 50.]], device=DEVICE)
    target = torch.zeros(1, 2, device=DEVICE)
    xd = torch.zeros(1, 2, device=DEVICE)
    for _ in range(200):
        xd = xd - timestep * _eval(att, xd, x, target, timestep=timestep)
        assert xd.abs().max().item() <= 0.3 + 1e-5, xd


def test_projection_leaves_the_drive_untouched_when_the_step_fits():
    """When the requested step lands inside the cap the term commands exactly
    what it would with speed control off, so the conical spring — and the
    steady-state error it sets — is unaffected. That is the near-goal regime,
    where the drive has collapsed; a saturated drive asks for more than the cap
    on its own and does get clamped. This is what the damper method cannot
    offer: it derates the drive to stay conditioned."""
    xd = torch.tensor([[0.01, 0.01]], device=DEVICE)
    near = torch.tensor([[1e-3, 0.]], device=DEVICE)
    timestep = 1. / 60.
    projected = _eval(_projection(velocity_max=1.0), xd, near, _TARGET,
                      timestep=timestep)
    uncapped = _eval(
        Attractor(True, _params(speed_control=False), DEVICE, graph_capturable=False),
        xd, near, _TARGET, timestep=timestep)
    # Bit-for-bit: an inactive cap subtracts an exactly-zero excess.
    assert torch.equal(projected, uncapped), (projected, uncapped)


def test_projection_preserves_direction_for_grouped_cap():
    """The grouped cap shrinks an over-speed group toward the cap without
    steering it, so a diagonal motion stays diagonal."""
    att = Attractor(True, _grouped(velocity_max=1.0), DEVICE,
                    graph_capturable=False)
    x = torch.tensor([[50., 50., 50.]], device=DEVICE)
    target = torch.zeros(1, 3, device=DEVICE)
    xd = torch.zeros(1, 3, device=DEVICE)
    timestep = 1. / 60.
    for _ in range(200):
        xd = xd - timestep * _eval(att, xd, x, target, timestep=timestep)
    speed = xd.norm().item()
    assert speed <= 1.0 + 1e-5, speed
    # x = (50, 50, 50), so the drive — and the settled velocity — is along the
    # diagonal; all three components stay equal.
    assert xd[0].max().item() - xd[0].min().item() < 1e-5, xd


