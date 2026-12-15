"""Headless speed-limit evaluation for the Rizon 4S + Sharpa GlobalFabric.

Drives a large fleet of robots with random targets resampled every 2 s and
checks that the velocity-limit regulators hold their configured caps:

  - arm cspace attractor  -> per-joint |q̇| caps (rad/s), measured in cspace mode
  - hand cspace attractor -> per-joint |q̇| cap (rad/s), measured in both modes
  - palm attractor        -> per-point Cartesian speed cap (m/s, grouped_l2),
                             measured in pose mode via finite-difference of the
                             palm taskmap positions

The limiters are SOFT dampers (self-sized against the conical drive), so the
expected signature is: steady-state speed settles at/under the cap, with a
bounded transient overshoot right after each retarget while accelerating
through the cap. We report both the global peak (includes transients) and a
"settled" window (>=1 s after each retarget) that isolates steady state.

Environment is empty (no obstacles) so the regulators are assessed in
isolation; self-collision repulsion is still active and is NOT governed by the
attractor limiter, so brief hand overshoot from finger self-repulsion is
expected and called out separately.

Usage:
    python scripts/eval_rizon_speed_limits.py --batch_size 1024 --total_time 24
"""
import argparse
import time

import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

parser = argparse.ArgumentParser(description="GlobalFabric speed-limit eval.")
parser.add_argument("--robot", type=str, default="rizon4s_sharpa",
                    help="Robot config name (e.g. rizon4s_sharpa, kuka_allegro). "
                         "Caps are read from the constructed attractors, so any "
                         "speed-controlled GlobalFabric robot works.")
parser.add_argument("--batch_size", type=int, default=1024, help="Fleet size (>=1024).")
parser.add_argument("--total_time", type=float, default=24.0, help="Sim seconds (>=20).")
parser.add_argument("--mode_block", type=float, default=6.0,
                    help="Seconds per action-mode block before switching.")
parser.add_argument("--retarget_period", type=float, default=2.0,
                    help="Seconds between random target resamples.")
parser.add_argument("--settle_time", type=float, default=1.0,
                    help="Seconds after a retarget before a sample counts as settled.")
parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--palm_conical_gain", type=float, default=None,
                    help="Override palm attractor conical_gain (sweeps the "
                         "drive/cap conditioning ratio mu=dt*gain/vmax).")
parser.add_argument("--pose_only", action="store_true",
                    help="Stay in palm-pose mode the whole run (stress the palm "
                         "regulator; more settled palm samples per second).")
parser.add_argument("--decimation", type=int, default=1,
                    help="Call fabric.rescale_velocity_max(D): divides every cap "
                         "by D so that fabric_velocity*D (as transmitted to a "
                         "downstream PD controller) stays within the original cap.")
args = parser.parse_args()


torch.manual_seed(args.seed)
torch.set_printoptions(precision=4)

device = f"cuda:{args.device}"
initialize_warp(str(args.device))

control_rate = 60.0
timestep = 1.0 / control_rate
batch_size = args.batch_size
steps_per_retarget = int(args.retarget_period * control_rate)
steps_per_block = int(args.mode_block * control_rate)
settle_steps = int(args.settle_time * control_rate)
num_steps = int(args.total_time * control_rate)

# --- Fabric + empty world -------------------------------------------------
world_model = WorldMeshesModel(batch_size=batch_size, max_objects_per_env=20,
                               device=device, world_filename=None)
object_ids, object_indicator, object_transforms, object_velocities = \
    world_model.get_object_ids()

fabric = GlobalFabric(args.robot + ".yaml", batch_size, device, timestep,
                      graph_capturable=False)
integrator = DisplacementIntegrator(fabric)
num_joints = fabric.num_joints

q = fabric.default_config.clone().contiguous()
qd = torch.zeros(batch_size, num_joints, device=device)
qdd = torch.zeros(batch_size, num_joints, device=device)

all_lower = fabric.lower_joint_limits()
all_upper = fabric.upper_joint_limits()

# --- Body parts, regulators, and their configured caps --------------------
arm_bp = fabric.arm_parts[0]
arm_name = arm_bp["name"]
arm_indices = arm_bp["joint_indices"]
hand_bp = next(bp for bp in fabric.cspace_parts if bp["type"] == "hand")
hand_name = hand_bp["name"]
hand_indices = hand_bp["joint_indices"]

arm_term = fabric.get_fabric_term(arm_name + "_cspace", "attractor")
hand_term = fabric.get_fabric_term(hand_name + "_cspace", "attractor")
palm_term = fabric.get_fabric_term(arm_name + "_palm", "attractor")
palm_taskmap = fabric.get_taskmap(arm_name + "_palm")

if args.palm_conical_gain is not None:
    # Override before the first force eval so both the drive scaling and the
    # self-sizing limiter gain (_build_speed_limit, built lazily on first eval)
    # pick up the new value.
    palm_term.params["conical_gain"] = args.palm_conical_gain

# Decimation rescale: divide every attractor cap by D. Called after construction
# and before stepping/capture, per the contract. Caps are read below AFTER this
# so all reporting is against the (reduced) in-fabric caps; the "transmitted"
# value fabric_velocity*D is what the downstream PD controller sees.
if args.decimation != 1:
    fabric.rescale_velocity_max(args.decimation)

assert arm_term._speed_control and hand_term._speed_control and palm_term._speed_control, \
    "expected speed_control enabled on arm, hand, and palm attractors"
assert palm_term._speed_control_mode == "grouped_l2"
palm_group_dim = palm_term._speed_control_group_dim

# --- Pre-allocated targets ------------------------------------------------
targets = {
    arm_name + "_cspace": fabric.default_config[:, arm_indices].clone(),
    arm_name + "_pose": torch.zeros(batch_size, 6, device=device),
    hand_name + "_cspace": fabric.default_config[:, hand_indices].clone(),
    "torque": torch.zeros(batch_size, num_joints, device=device),
}

with torch.no_grad():
    init_palm_pose = fabric.get_palm_pose(q.detach(), "euler_zyx", arm_name=arm_name).clone()
    targets[arm_name + "_pose"].copy_(init_palm_pose)
x_sign = 1.0 if init_palm_pose[0, 0].item() > 0 else -1.0

common_sphere_weights = fabric.create_sphere_repulsion_weights()

# --- Effective caps --------------------------------------------------------
# One step materializes every attractor's cap buffers. Read the caps from
# effective_velocity_max rather than params["velocity_max"] so speed_scale and
# the decimation rescale are both included: the raw param reports the
# underated cap, which wherever speed_scale < 1 pinned every settled/cap ratio
# at speed_scale and left the verdict below unable to fail.
fabric.set_action_mode("cspace_pos")
fabric.set_features(
    targets,
    batched_cspace_position=q.detach(),
    batched_cspace_velocity=qd.detach(),
    object_ids=object_ids,
    object_indicator=object_indicator,
    object_transforms=object_transforms,
    object_velocities=object_velocities,
    sphere_repulsion_weights=common_sphere_weights)
integrator.step(q.detach(), qd.detach(), qdd.detach(), timestep)

arm_caps = arm_term.effective_velocity_max[0].clone()          # (7,)
hand_cap = hand_term.effective_velocity_max[0, 0].item()
palm_cap = palm_term.effective_velocity_max[0, 0, 0].item()
palm_conical_gain = float(palm_term.params["conical_gain"])
palm_mu = timestep * palm_conical_gain / palm_cap

print(f"Fleet: {batch_size} robots | {args.total_time:.0f}s | dt={timestep:.4f}")
print(f"arm caps (rad/s):  {arm_caps.tolist()}")
print(f"hand cap (rad/s):  {hand_cap}")
print(f"palm cap (m/s):    {palm_cap}  (grouped_l2, group_dim={palm_group_dim})")

# --- Running statistics ----------------------------------------------------
class SpeedStat:
    """Accumulates peak / settled-window speed stats vs a per-channel cap."""
    def __init__(self, caps):
        self.caps = caps                                  # (C,)
        self.peak = torch.zeros_like(caps)                # global max per channel
        self.settled_peak = torch.zeros_like(caps)
        self.settled_over = torch.zeros_like(caps)        # samples over cap
        self.settled_total = 0

    def update(self, speeds, settled):
        # speeds: (B, C) absolute speeds this step; settled: bool this step
        self.peak = torch.maximum(self.peak, speeds.max(dim=0).values)
        if settled:
            self.settled_peak = torch.maximum(self.settled_peak, speeds.max(dim=0).values)
            self.settled_over += (speeds > self.caps).sum(dim=0)
            self.settled_total += speeds.shape[0]

    def report(self, name, unit):
        peak_ratio = (self.peak / self.caps).max().item()
        settled_ratio = (self.settled_peak / self.caps).max().item()
        over_frac = (self.settled_over.sum().item()
                     / max(1, self.settled_total * self.caps.numel()))
        print(f"\n[{name}] cap unit={unit}")
        print(f"  global peak / cap (incl. transients):  {peak_ratio:.3f}x")
        print(f"  settled peak / cap (>= settle window):  {settled_ratio:.3f}x")
        print(f"  settled samples over cap:               {over_frac * 100:.3f}%")
        worst = (self.peak / self.caps)
        wi = int(worst.argmax().item())
        print(f"  worst channel {wi}: peak={self.peak[wi].item():.3f} "
              f"cap={self.caps[wi].item():.3f}")
        return peak_ratio, settled_ratio, over_frac


arm_stat = SpeedStat(arm_caps)
hand_stat = SpeedStat(torch.full((len(hand_indices),), hand_cap, device=device))
# palm channels = one per control point (grouped_l2 caps each point's L2 speed)
palm_pos0, _ = palm_taskmap(q.detach(), None)
num_palm_points = palm_pos0.shape[1] // palm_group_dim
palm_stat = SpeedStat(torch.full((num_palm_points,), palm_cap, device=device))
palm_prev = palm_pos0.clone()

modes = ["cspace_pos", "arm_pose_other_cspace_pos"]


def sample_cspace(indices, out):
    lo, hi = all_lower[indices], all_upper[indices]
    out.copy_(lo + (hi - lo) * torch.rand(batch_size, len(indices), device=device))


def sample_palm_pose(out):
    p = init_palm_pose.clone()
    p[:, 0] = x_sign * (0.3 + 0.5 * torch.rand(batch_size, device=device))
    p[:, 1] = 1.0 * torch.rand(batch_size, device=device) - 0.5
    p[:, 2] = 0.2 + 0.7 * torch.rand(batch_size, device=device)
    p[:, 3:] = init_palm_pose[:, 3:] + \
        (torch.pi / 3) * (2 * torch.rand(batch_size, 3, device=device) - 1)
    out.copy_(p)


# --- Main loop -------------------------------------------------------------
start = time.time()
for i in range(num_steps):
    if args.pose_only:
        mode = "arm_pose_other_cspace_pos"
    else:
        mode = modes[(i // steps_per_block) % len(modes)]
    steps_into_target = i % steps_per_retarget
    settled = steps_into_target >= settle_steps

    if steps_into_target == 0:
        # Retarget for the current mode.
        sample_cspace(hand_indices, targets[hand_name + "_cspace"])
        if mode == "cspace_pos":
            sample_cspace(arm_indices, targets[arm_name + "_cspace"])
        else:
            sample_palm_pose(targets[arm_name + "_pose"])

    fabric.set_action_mode(mode)
    fabric.set_features(
        targets,
        batched_cspace_position=q.detach(),
        batched_cspace_velocity=qd.detach(),
        object_ids=object_ids,
        object_indicator=object_indicator,
        object_transforms=object_transforms,
        object_velocities=object_velocities,
        sphere_repulsion_weights=common_sphere_weights)
    q, qd, qdd = integrator.step(q.detach(), qd.detach(), qdd.detach(), timestep)

    # --- Measure realized speeds in each regulator's space ---
    # Hand cspace speeds (regulated in both modes).
    hand_stat.update(torch.abs(qd[:, hand_indices]), settled)
    # Arm cspace joint speeds (regulated only when arm is cspace-driven).
    if mode == "cspace_pos":
        arm_stat.update(torch.abs(qd[:, arm_indices]), settled)
    # Palm per-point Cartesian speed (regulated only in pose mode); finite-diff
    # of the palm taskmap positions in the pose_target_frame (base_link = world).
    palm_pos, _ = palm_taskmap(q.detach(), None)
    if mode != "cspace_pos":
        palm_vel = (palm_pos - palm_prev) / timestep
        palm_vel = palm_vel.reshape(batch_size, num_palm_points, palm_group_dim)
        palm_speed = torch.linalg.norm(palm_vel, dim=2)  # (B, P)
        palm_stat.update(palm_speed, settled)
    palm_prev = palm_pos.clone()

    if i % steps_per_block == 0:
        print(f"  t={i * timestep:5.1f}s  mode={mode:28s} "
              f"wall={time.time() - start:5.1f}s")

wall = time.time() - start
print(f"\nStepped {num_steps} steps x {batch_size} robots in {wall:.1f}s "
      f"({num_steps / wall:.0f} steps/s)")

# --- Assessment ------------------------------------------------------------
print("\n" + "=" * 62)
print("SPEED-LIMIT ASSESSMENT")
print("=" * 62)
arm_r = arm_stat.report("ARM joint velocity", "rad/s")
hand_r = hand_stat.report("HAND joint velocity", "rad/s")
palm_r = palm_stat.report("PALM point speed", "m/s")

# Point 0 is the palm origin (the true TCP whose linear speed the 1 m/s spec
# refers to); points 1..6 are orientation-encoding offsets whose speed also
# carries the rotational term (v + w x r), so they legitimately run faster.
print("  per-point peak / settled-peak (m/s):")
for p in range(num_palm_points):
    label = "origin/TCP" if p == 0 else "orient-off"
    print(f"    point {p} ({label}): peak={palm_stat.peak[p].item():.3f} "
          f"settled={palm_stat.settled_peak[p].item():.3f}")
tcp_peak = palm_stat.peak[0].item()
tcp_settled = palm_stat.settled_peak[0].item()
print(f"  TCP (point 0) peak/cap={tcp_peak / palm_cap:.3f}x  "
      f"settled/cap={tcp_settled / palm_cap:.3f}x")
palm_over_frac = (palm_stat.settled_over.sum().item()
                  / max(1, palm_stat.settled_total * palm_stat.caps.numel()))
print(f"SWEEP gain={palm_conical_gain:.1f} mu={palm_mu:.3f} "
      f"tcp_settled={tcp_settled / palm_cap:.3f} tcp_peak={tcp_peak / palm_cap:.3f} "
      f"palm_settled_peak={palm_r[1]:.3f} palm_over={palm_over_frac * 100:.2f}%")

# Decimation contract check: the in-fabric caps below are already reduced by D,
# so *_r[1] (settled / rescaled-cap) staying ~1.0 means the transmitted value
# fabric_velocity*D lands back on the ORIGINAL cap. Also report absolute settled
# fabric speed (should be original/D) to show the reduction happened.
D = args.decimation
arm_settled_abs = arm_stat.settled_peak.max().item()
print(f"DECIM d={D} "
      f"arm: cap_now={arm_caps.max().item():.3f} (orig {arm_caps.max().item() * D:.3f}) "
      f"settled_abs={arm_settled_abs:.3f} ratio_vs_cap={arm_r[1]:.3f} "
      f"transmitted(x{D})={arm_settled_abs * D:.3f} | "
      f"palm_tcp: cap_now={palm_cap:.3f} (orig {palm_cap * D:.3f}) "
      f"settled_abs={tcp_settled:.3f} ratio_vs_cap={tcp_settled / palm_cap:.3f} "
      f"transmitted(x{D})={tcp_settled * D:.3f}")


def verdict(name, r, settled_tol, transient_tol):
    _, settled_ratio, over_frac = r
    if settled_ratio <= settled_tol and over_frac < 0.01:
        tag = "PASS"
    elif settled_ratio <= transient_tol:
        tag = "PASS (soft-limit transient)"
    else:
        tag = "CONCERN"
    print(f"  {name:20s} -> {tag}  (settled {settled_ratio:.2f}x)")
    return tag


print("\nVerdicts (settled speed should sit at/under cap; caps are soft dampers):")
verdict("arm", arm_r, settled_tol=1.10, transient_tol=1.40)
verdict("hand", hand_r, settled_tol=1.10, transient_tol=1.40)
verdict("palm", palm_r, settled_tol=1.10, transient_tol=1.40)
print("\nDone")
