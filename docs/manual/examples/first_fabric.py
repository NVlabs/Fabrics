"""Drive a batch of robots to a joint-space target with a GlobalFabric, without a simulator.

The fabric integrates its own state: each step evaluates the fabric at the current joint
position and velocity and the integrator returns the next ones. The robots avoid the boxes
of the robot's packaged world while they move.
"""

import argparse

import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--robot", default="franka", help="Robot config name in src/fabrics_sim/robot_configs/."
)
parser.add_argument("--device", default="cpu", help="Torch/Warp device, for example cpu or cuda:0.")
parser.add_argument(
    "--batch_size", type=int, default=4, help="Number of robots evaluated together."
)
args = parser.parse_args()

timestep_s = 1 / 60
initialize_warp("first_fabric")
world = WorldMeshesModel(
    batch_size=args.batch_size,
    max_objects_per_env=20,
    device=args.device,
    world_filename=f"{args.robot}_boxes",
)
fabric = GlobalFabric(
    f"{args.robot}.yaml", args.batch_size, args.device, timestep_s, graph_capturable=False
)
integrator = DisplacementIntegrator(fabric)

q = fabric.default_config.clone()
qd = torch.zeros_like(q)
qdd = torch.zeros_like(q)

# Every body part tracks a joint-space target halfway between its joint limits.
target = 0.5 * (fabric.lower_joint_limits() + fabric.upper_joint_limits())
targets = {"torque": torch.zeros_like(q)}
for part in fabric.arm_parts:
    targets[part["name"] + "_pose"] = torch.zeros(args.batch_size, 6, device=args.device)
for part in [*fabric.arm_parts, *fabric.cspace_parts]:
    targets[part["name"] + "_cspace"] = (
        target[part["joint_indices"]].expand(args.batch_size, -1).clone()
    )
fabric.set_action_mode("cspace_pos")

object_ids, object_indicator, object_transforms, object_velocities = world.get_object_ids()
# Joint errors mix radians (revolute joints) and metres (prismatic joints such as fingers).
print(f"{args.robot}: {args.batch_size} robots, {fabric.num_joints} joints each")
print(f"start: max joint error {(q - target).abs().max().item():.3f}")
# set_features refreshes collision_status for the state it is given, so the flag is
# accumulated over every evaluated state, the final one included.
collided = torch.zeros(args.batch_size, dtype=torch.bool, device=args.device)
for step in range(1, 121):
    fabric.set_features(
        targets, q, qd, object_ids, object_indicator, object_transforms, object_velocities
    )
    collided |= fabric.collision_status
    q, qd, qdd = integrator.step(q, qd, qdd, timestep_s)
    if step % 30 == 0:
        print(f"{step * timestep_s:.1f} s: max joint error {(q - target).abs().max().item():.3f}")
fabric.set_features(
    targets, q, qd, object_ids, object_indicator, object_transforms, object_velocities
)
collided |= fabric.collision_status
print(f"in collision at any step: {bool(collided.any())}")
