"""Verify that the attractor velocity caps are actually enforced, per robot.

Rolls a fleet of each robot out and reports the peak speed of every
speed-controlled attractor as a multiple of its effective cap. A cap only binds
while its attractor is the term driving the motion, so the rollout runs three
phases, each driving one group hard and holding the rest at rest:

  1. arm / base / leg cspace — randomized joint targets, cspace_pos mode.
  2. palm — randomized pose targets well outside the workspace,
     arm_pose_other_cspace_pos mode.
  3. hand cspace — fingers reversed between fully closed and fully open. Random
     within-limits targets barely move a finger, so only a full-stroke reversal
     gives the hand attractor room to accelerate toward its cap.

The damper is a soft one — it cancels half the conical drive exactly at the cap
and all of it a few percent above — so a bound ratio is expected to sit slightly
above 1.0, not at or below it. Phases 1 and 2 drop samples in the first
settle_time after each retarget, so their number is steady-state rather than the
transient of a fresh, far-away target. Phase 3 does not: fingers cross their
whole range in a fraction of a second and never reach a steady state, so the
whole stroke is the measurement.

A cap the rollout never pushes against proves nothing, so anything peaking below
EXERCISED_THRESHOLD is reported as unexercised rather than as a pass.

Usage:
    python scripts/verify_speed_limits.py
    python scripts/verify_speed_limits.py --robots franka droid --batch_size 32
"""
import argparse

import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

ALL_ROBOTS = ["franka", "droid", "rizon4s_sharpa"]

# The damper settles a few percent above the cap by design, and a retarget can
# transiently push past that before the ramp saturates. Mirrors the thresholds
# in scripts/eval_rizon_speed_limits.py.
SETTLED_TOLERANCE = 1.10
TRANSIENT_TOLERANCE = 1.40

# A cap the rollout never pushes against proves nothing — a damper that was
# silently disabled would still "pass". Anything below this is reported as
# unexercised rather than as evidence of enforcement. Hand caps are deliberately
# slack (they exist to bound a runaway, not to shape normal motion), so this is
# informational rather than a failure.
EXERCISED_THRESHOLD = 0.90

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--robots", nargs="+", default=ALL_ROBOTS, choices=ALL_ROBOTS)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--total_time", type=float, default=12.0)
parser.add_argument("--retarget_period", type=float, default=2.0,
                    help="Seconds between fresh random targets.")
parser.add_argument("--settle_time", type=float, default=1.0,
                    help="Seconds after a retarget before a sample counts.")
parser.add_argument("--pose_offset", type=float, default=1.5,
                    help="Metres of random palm-target offset in pose phase. "
                         "Deliberately larger than the workspace: the point is "
                         "to drive every palm past its cap so the limiter is "
                         "actually exercised, not to reach the target.")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()


DEVICE = "cuda:0"
CONTROL_RATE = 60.0
TIMESTEP = 1.0 / CONTROL_RATE


def build(robot_name):
    initialize_warp("0")
    fabric = GlobalFabric(f"{robot_name}.yaml", args.batch_size, DEVICE, TIMESTEP,
                          graph_capturable=False)
    world = WorldMeshesModel(batch_size=args.batch_size, max_objects_per_env=1,
                             device=DEVICE, world_filename=None)
    return fabric, world


def roll_out(fabric, world, action_mode, randomize, track_names, settle_time):
    """Roll out under `randomize`, returning peak speed/cap for each attractor
    whose taskmap name is in `track_names`.

    Samples in the first `settle_time` after each retarget are dropped. Long
    reaches cruise at the cap, so dropping the approach transient is what makes
    the number a steady-state one. Short-travel joints (fingers) never cruise —
    the whole stroke IS the transient — so that phase passes 0 and reports the
    peak over the stroke instead."""
    integrator = DisplacementIntegrator(fabric)
    object_ids, object_indicator, object_transforms, object_velocities = \
        world.get_object_ids()
    sphere_weights = fabric.create_sphere_repulsion_weights()

    num_joints = fabric.num_joints
    q = fabric.default_config.clone().contiguous()
    qd = torch.zeros(args.batch_size, num_joints, device=DEVICE)
    qdd = torch.zeros(args.batch_size, num_joints, device=DEVICE)

    targets = {}
    for body_part in fabric.body_parts:
        targets[body_part["name"] + "_cspace"] = \
            q[:, body_part["joint_indices"]].clone()
    for arm_part in fabric.arm_parts:
        with torch.no_grad():
            targets[arm_part["name"] + "_pose"] = fabric.get_palm_pose(
                q, "euler_zyx", arm_name=arm_part["name"]).detach().clone()
    targets["torque"] = torch.zeros(args.batch_size, num_joints, device=DEVICE)
    rest_pose = {name: t.clone() for name, t in targets.items()}

    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(args.seed)

    retarget_steps = int(args.retarget_period * CONTROL_RATE)
    settle_steps = int(settle_time * CONTROL_RATE)
    tracked = None
    peaks = {}

    for step in range(int(args.total_time * CONTROL_RATE)):
        steps_into_target = step % retarget_steps
        if steps_into_target == 0:
            randomize(fabric, targets, rest_pose, generator,
                      step // retarget_steps)

        fabric.set_action_mode(action_mode)
        fabric.set_features(
            targets,
            batched_cspace_position=q.detach(),
            batched_cspace_velocity=qd.detach(),
            object_ids=object_ids,
            object_indicator=object_indicator,
            object_transforms=object_transforms,
            object_velocities=object_velocities,
            sphere_repulsion_weights=sphere_weights)
        q, qd, qdd = integrator.step(q.detach(), qd.detach(), qdd.detach(),
                                     TIMESTEP)

        if tracked is None:
            # Caps only exist once the first force eval has materialized them.
            speed_controlled = set(fabric.speed_controlled_taskmaps())
            tracked = [(name, fabric.get_fabric_term(name, "attractor"))
                       for name in track_names if name in speed_controlled]
            peaks = {name: 0.0 for name, _ in tracked}
        if steps_into_target < settle_steps:
            continue

        for name, term in tracked:
            # Measure in the attractor's own space: the taskmap velocity it
            # actually damps (ẋ = J q̇), not the joint velocity.
            jac = fabric.taskmap_containers[name].jac
            taskmap_vel = torch.bmm(jac, qd.detach().unsqueeze(2)).squeeze(2)
            cap = term.effective_velocity_max
            if term.speed_control_mode == "grouped_l2":
                # cap is (B, num_groups, 1), so its middle dim is the group count.
                grouped = taskmap_vel.reshape(taskmap_vel.shape[0],
                                              cap.shape[1], -1)
                speed = torch.linalg.norm(grouped, dim=2, keepdim=True)
            else:
                speed = torch.abs(taskmap_vel)
            ratio = (speed / cap).max().item()
            peaks[name] = max(peaks[name], ratio)

    return tracked, peaks


def randomize_cspace(fabric, targets, rest_pose, generator, retarget_index):
    """Fresh random joint targets for every body part — what drives the cspace
    attractors up against their caps."""
    lower = fabric.lower_joint_limits()
    upper = fabric.upper_joint_limits()
    uniform = torch.rand(args.batch_size, fabric.num_joints, generator=generator,
                         device=DEVICE)
    sample = lower + (upper - lower) * uniform
    for body_part in fabric.body_parts:
        targets[body_part["name"] + "_cspace"].copy_(
            sample[:, body_part["joint_indices"]])


def drive_hands_full_stroke(fabric, targets, rest_pose, generator, retarget_index):
    """Alternate every hand between fully closed and fully open, holding the rest
    of the robot at its rest target. Fingers have short travel and slack caps, so
    a random within-limits target never reaches them — only a full-stroke reversal
    gives the hand attractor room to accelerate to its cap."""
    for name, target in rest_pose.items():
        targets[name].copy_(target)
    limits = (fabric.lower_joint_limits() if retarget_index % 2 == 0
              else fabric.upper_joint_limits())
    for body_part in fabric.body_parts:
        if body_part["type"] == "hand":
            targets[body_part["name"] + "_cspace"].copy_(
                limits[body_part["joint_indices"]].expand(args.batch_size, -1))


def randomize_pose(fabric, targets, rest_pose, generator, retarget_index):
    """Fresh random palm-position targets, offset from the rest pose, with the
    other body parts held at rest so the palm attractor drives the motion."""
    for name, target in rest_pose.items():
        targets[name].copy_(target)
    for arm_part in fabric.arm_parts:
        key = arm_part["name"] + "_pose"
        offset = args.pose_offset * (
            2.0 * torch.rand(args.batch_size, 3, generator=generator,
                             device=DEVICE) - 1.0)
        targets[key][:, :3] += offset


print(f"Fleet {args.batch_size} | {args.total_time:.0f}s per phase | retarget "
      f"every {args.retarget_period:.0f}s | settled window > "
      f"{args.settle_time:.0f}s\n")

worst = 0.0
over = []
unexercised = []
for robot_name in args.robots:
    print(f"{robot_name}:")
    fabric, world = build(robot_name)
    hand_names = [bp["name"] + "_cspace" for bp in fabric.body_parts
                  if bp["type"] == "hand"]
    other_names = [bp["name"] + "_cspace" for bp in fabric.body_parts
                   if bp["type"] != "hand"]
    palm_names = [ap["name"] + "_palm" for ap in fabric.arm_parts]

    phases = [
        ("cspace_pos", randomize_cspace, other_names, args.settle_time),
        ("arm_pose_other_cspace_pos", randomize_pose, palm_names,
         args.settle_time),
        # Fingers cross their whole range in a fraction of a second, so there is
        # no steady state to settle into — measure the peak across the stroke.
        ("cspace_pos", drive_hands_full_stroke, hand_names, 0.0),
    ]
    tracked_all, peaks_all = [], {}
    for index, (action_mode, randomize, track_names, settle_time) in enumerate(phases):
        if index > 0:
            # A fresh fabric per phase so one phase's transients cannot leak
            # into the next phase's settled window.
            fabric, world = build(robot_name)
        tracked, peaks = roll_out(fabric, world, action_mode, randomize,
                                  track_names, settle_time)
        tracked_all += tracked
        peaks_all.update(peaks)
    for name, term in tracked_all:
        ratio = peaks_all[name]
        worst = max(worst, ratio)
        if ratio < EXERCISED_THRESHOLD:
            verdict = "cap never reached (not exercised)"
            unexercised.append(f"{robot_name}/{name} peaked at {ratio:.2f}x")
        elif ratio <= SETTLED_TOLERANCE:
            verdict = "PASS"
        elif ratio <= TRANSIENT_TOLERANCE:
            verdict = "PASS (soft-limit transient)"
        else:
            verdict = "OVER"
            over.append(f"{robot_name}/{name} at {ratio:.2f}x")
        cap = term.effective_velocity_max.flatten()[0].item()
        print(f"  {name:24s} {term.speed_control_mode:14s} cap0={cap:.4f} "
              f"settled/cap={ratio:.3f}x  {verdict}")
    print()

print(f"worst settled/cap across all robots: {worst:.3f}x")
if unexercised:
    print("\nCaps never reached — these lines are not evidence of enforcement:")
    for entry in unexercised:
        print(f"  {entry}")
if over:
    print("\nOVER TOLERANCE: " + "; ".join(over))
raise SystemExit(1 if over else 0)
