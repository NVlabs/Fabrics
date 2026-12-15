"""Eager-mode kernel/shape profile of one GlobalFabric step (companion to
bench_global_fabric.py — eager runs the same torch ops the capture records)."""

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--rows", type=int, default=14)
    args = ap.parse_args()
    device, dt, batch = "cuda:0", 1.0 / 60.0, args.batch

    initialize_warp("0")
    fabric = GlobalFabric("kuka_allegro.yaml", batch, device, dt, graph_capturable=False)
    fabric.set_action_mode("arm_pose_other_cspace_pos")
    world = WorldMeshesModel(batch_size=batch, max_objects_per_env=20, device=device, world_dict={})
    oi, oin, ot, ov = world.get_object_ids()
    n = fabric.num_joints
    q = fabric.default_config.clone()
    qd = torch.zeros(batch, n, device=device)
    qdd = torch.zeros_like(qd)
    targets = {}
    for bp in fabric.arm_parts:
        targets[bp["name"] + "_cspace"] = fabric.default_config[:, bp["joint_indices"]].clone()
        targets[bp["name"] + "_pose"] = torch.zeros(batch, 6, device=device)
    for bp in fabric.cspace_parts:
        targets[bp["name"] + "_cspace"] = fabric.default_config[:, bp["joint_indices"]].clone()
    targets["torque"] = torch.zeros(batch, n, device=device)
    common = dict(
        batched_cspace_position=q.detach(),
        batched_cspace_velocity=qd.detach(),
        object_ids=oi,
        object_indicator=oin,
        object_transforms=ot,
        object_velocities=ov,
        sphere_repulsion_weights=fabric.create_sphere_repulsion_weights(),
        cspace_damping_gain=torch.ones(batch, 1, device=device),
        energy_target=torch.zeros(batch, device=device),
    )
    integ = DisplacementIntegrator(fabric)

    def step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fabric.set_features(targets, **common)
        return integ.step(q.detach(), qd.detach(), qdd.detach(), dt)

    step()
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=True
    ) as prof:
        step()
        torch.cuda.synchronize()
    print(
        prof.key_averages(group_by_input_shape=True).table(
            sort_by="cuda_time_total",
            row_limit=args.rows,
            max_name_column_width=30,
            max_shapes_column_width=60,
        )
    )


if __name__ == "__main__":
    main()
