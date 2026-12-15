"""Direct rigid-body acceleration at zero joint acceleration."""

from contextlib import nullcontext
from functools import cache

import torch
import warp as wp

from fabrics_sim.prod.kinematics import Kinematics
from fabrics_sim.utils.warp_compat import WP_JOINT_PRISMATIC, WP_JOINT_REVOLUTE


@cache
def make_curvature_kernel(differentiable: bool) -> wp.Kernel:
    """Specialize inference to omit the intermediate storage needed by reverse-mode."""

    @wp.func
    def link_motion(
        batch: int,
        target: int,
        q: wp.array2d(dtype=float),
        qd: wp.array2d(dtype=float),
        paths: wp.array2d(dtype=int),
        joint_types: wp.array(dtype=int),
        link2cspace: wp.array(dtype=int),
        parent_frames: wp.array(dtype=wp.transform),
        child_frames: wp.array(dtype=wp.transform),
        axes: wp.array(dtype=wp.vec3),
        slot: int,
        poses: wp.array3d(dtype=wp.transform),
        velocities: wp.array3d(dtype=wp.spatial_vector),
        accelerations: wp.array3d(dtype=wp.spatial_vector),
    ) -> tuple[wp.transform, wp.vec3, wp.vec3, wp.vec3, wp.vec3]:
        pose = wp.transform_identity()
        velocity = wp.vec3()
        acceleration = wp.vec3()
        omega = wp.vec3()
        alpha = wp.vec3()
        # Reverse-mode needs each state, not the overwritten loop temporaries.
        # Store them only for gradients; inference carries just the current state.
        if wp.static(differentiable):
            poses[batch, slot, 0] = pose
            velocities[batch, slot, 0] = wp.spatial_vector()
            accelerations[batch, slot, 0] = wp.spatial_vector()
        for i in range(paths[target, 0]):
            if wp.static(differentiable):
                pose = poses[batch, slot, i]
                velocity = wp.spatial_bottom(velocities[batch, slot, i])
                omega = wp.spatial_top(velocities[batch, slot, i])
                acceleration = wp.spatial_bottom(accelerations[batch, slot, i])
                alpha = wp.spatial_top(accelerations[batch, slot, i])
            link = paths[target, i + 1]
            joint = pose * parent_frames[link]
            offset = wp.transform_get_translation(joint) - wp.transform_get_translation(pose)
            joint_velocity = velocity + wp.cross(omega, offset)
            joint_acceleration = (
                acceleration + wp.cross(alpha, offset) + wp.cross(omega, wp.cross(omega, offset))
            )
            axis = wp.transform_vector(joint, axes[link])
            motion = wp.transform_identity()
            if joint_types[link] == WP_JOINT_REVOLUTE:
                index = link2cspace[link]
                motion = wp.transform(
                    wp.vec3(), wp.quat_from_axis_angle(axes[link], q[batch, index])
                )
                alpha = alpha + wp.cross(omega, axis * qd[batch, index])
                omega = omega + axis * qd[batch, index]
            elif joint_types[link] == WP_JOINT_PRISMATIC:
                index = link2cspace[link]
                displacement = axis * q[batch, index]
                slide_velocity = axis * qd[batch, index]
                joint_acceleration = (
                    joint_acceleration
                    + wp.cross(alpha, displacement)
                    + wp.cross(omega, wp.cross(omega, displacement))
                    + 2.0 * wp.cross(omega, slide_velocity)
                )
                joint_velocity = joint_velocity + wp.cross(omega, displacement) + slide_velocity
                motion = wp.transform(axes[link] * q[batch, index], wp.quat_identity())
            moving_joint = joint * motion
            pose = moving_joint * wp.transform_inverse(child_frames[link])
            offset_child = wp.transform_get_translation(pose) - wp.transform_get_translation(
                moving_joint
            )
            velocity = joint_velocity + wp.cross(omega, offset_child)
            acceleration = (
                joint_acceleration
                + wp.cross(alpha, offset_child)
                + wp.cross(omega, wp.cross(omega, offset_child))
            )
            if wp.static(differentiable):
                poses[batch, slot, i + 1] = pose
                velocities[batch, slot, i + 1] = wp.spatial_vector(omega, velocity)
                accelerations[batch, slot, i + 1] = wp.spatial_vector(alpha, acceleration)
        if wp.static(differentiable):
            last = paths[target, 0]
            pose = poses[batch, slot, last]
            velocity = wp.spatial_bottom(velocities[batch, slot, last])
            omega = wp.spatial_top(velocities[batch, slot, last])
            acceleration = wp.spatial_bottom(accelerations[batch, slot, last])
            alpha = wp.spatial_top(accelerations[batch, slot, last])
        return pose, velocity, acceleration, omega, alpha

    @wp.kernel(module="unique", enable_backward=differentiable)
    def curvature_kernel(
        q: wp.array2d(dtype=float),
        qd: wp.array2d(dtype=float),
        targets: wp.array(dtype=wp.int64),
        reference: int,
        paths: wp.array2d(dtype=int),
        joint_types: wp.array(dtype=int),
        link2cspace: wp.array(dtype=int),
        parent_frames: wp.array(dtype=wp.transform),
        child_frames: wp.array(dtype=wp.transform),
        axes: wp.array(dtype=wp.vec3),
        result: wp.array2d(dtype=wp.vec3),
        poses: wp.array3d(dtype=wp.transform),
        velocities: wp.array3d(dtype=wp.spatial_vector),
        accelerations: wp.array3d(dtype=wp.spatial_vector),
    ):
        batch, target = wp.tid()
        pose, velocity, acceleration, omega, alpha = link_motion(
            batch,
            int(targets[target]),
            q,
            qd,
            paths,
            joint_types,
            link2cspace,
            parent_frames,
            child_frames,
            axes,
            target,
            poses,
            velocities,
            accelerations,
        )
        if reference >= 0:
            ref_pose, ref_velocity, ref_acceleration, ref_omega, ref_alpha = link_motion(
                batch,
                reference,
                q,
                qd,
                paths,
                joint_types,
                link2cspace,
                parent_frames,
                child_frames,
                axes,
                target + targets.shape[0],
                poses,
                velocities,
                accelerations,
            )
            delta = wp.transform_get_translation(pose) - wp.transform_get_translation(ref_pose)
            # Differentiate R_ref^T (p - p_ref) twice, including the rotating frame's Coriolis term.
            acceleration = wp.transform_vector(
                wp.transform_inverse(ref_pose),
                acceleration
                - ref_acceleration
                - wp.cross(ref_alpha, delta)
                - 2.0 * wp.cross(ref_omega, velocity - ref_velocity)
                + wp.cross(ref_omega, wp.cross(ref_omega, delta)),
            )
        result[batch, target] = acceleration

    return curvature_kernel


class RobotCurvature(torch.autograd.Function):
    """Own the curvature tape and buffers for each autograd invocation."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        qd: torch.Tensor,
        targets: torch.Tensor,
        reference: int,
        kin: Kinematics,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, qd)
        ctx.q = wp.from_torch(q.detach().contiguous(), requires_grad=False)
        ctx.qd = wp.from_torch(qd.detach().contiguous(), requires_grad=False)
        result = torch.empty((q.shape[0], targets.numel(), 3), device=q.device, dtype=q.dtype)
        ctx.result = wp.from_torch(result, dtype=wp.vec3, requires_grad=False)
        differentiable = any(ctx.needs_input_grad[:2])
        shape = (
            (q.shape[0], targets.numel() * (2 if reference >= 0 else 1), kin.link_paths.shape[1])
            if differentiable
            else (0, 0, 0)
        )
        ctx.storage = tuple(
            torch.empty((*shape, width), device=q.device, dtype=q.dtype) for width in (7, 6, 6)
        )
        ctx.scratch = tuple(
            wp.from_torch(value, dtype=dtype, requires_grad=False)
            for value, dtype in zip(
                ctx.storage, (wp.transform, wp.spatial_vector, wp.spatial_vector), strict=True
            )
        )
        ctx.tape = wp.Tape() if differentiable else None
        with ctx.tape if differentiable else nullcontext():
            wp.launch(
                make_curvature_kernel(differentiable),
                dim=(q.shape[0], targets.numel()),
                inputs=[
                    ctx.q,
                    ctx.qd,
                    wp.from_torch(targets),
                    reference,
                    kin.link_paths,
                    kin.joint_types,
                    kin.link2cspace,
                    kin.joint_transforms_in_parent_coords,
                    kin.joint_transforms_in_child_coords,
                    kin.local_joint_axes,
                ],
                outputs=[ctx.result, *ctx.scratch],
                device=kin.device,
            )
        return result.reshape(q.shape[0], -1)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        q, qd = ctx.saved_tensors
        dq, dqd = torch.zeros_like(q), torch.zeros_like(qd)
        ctx.q.grad = wp.from_torch(dq, requires_grad=False)
        ctx.qd.grad = wp.from_torch(dqd, requires_grad=False)
        ctx.result.grad = wp.from_torch(
            grad.contiguous().reshape(q.shape[0], -1, 3), dtype=wp.vec3, requires_grad=False
        )
        for array, value in zip(ctx.scratch, ctx.storage, strict=True):
            array.grad = wp.from_torch(
                torch.zeros_like(value), dtype=array.dtype, requires_grad=False
            )
        ctx.tape.backward()
        return dq, dqd, None, None, None
