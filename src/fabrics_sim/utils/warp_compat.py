"""Lazy Newton access and Warp aliases used by fabrics-sim.

Do not import Newton at module load: it loads PXR. When rendering, Isaac must
start first so Newton shares Kit's USD libraries instead of loading another build.
"""

import torch
import warp as wp


def ensure_warp_torch():
    """Expose the legacy ``wp.torch`` namespace on newer Warp installs."""
    if hasattr(wp, "torch"):
        return wp.torch
    wp.torch = wp
    return wp.torch


ensure_warp_torch()


def warp_to_torch(array: wp.array) -> torch.Tensor:
    """Wrap Warp storage and its adjoint, including allocations inside CUDA capture."""
    if array.device.is_capturing:
        # Older Torch/Warp combinations query pointer attributes through the
        # CUDA array interface. A captured allocation is not materialized yet;
        # DLPack supplies its device explicitly and keeps the Warp owner alive.
        tensor = torch.from_dlpack(wp.to_dlpack(array))
        tensor.requires_grad_(array.requires_grad)
        if array.requires_grad:
            tensor.grad = torch.from_dlpack(wp.to_dlpack(array.grad))
        return tensor
    return wp.torch.to_torch(array)


def borrow_warp_output_grad(array: wp.array, gradient: torch.Tensor) -> None:
    """Borrow a read-only adjoint for an array used only as a kernel output.

    The caller must not clear this adjoint with ``Tape.zero()``. New Warp
    versions also need ``retain_grad`` to stop backward from consuming it;
    legacy Warp already leaves output adjoints intact.
    """
    array.grad = wp.torch.from_torch(
        gradient.detach().contiguous(), dtype=array.dtype, requires_grad=False
    )
    if hasattr(array, "retain_grad"):
        array.retain_grad = True


# Retained for consumers that use this capability flag. Newton is required.
HAS_NEWTON = True

# Joint-type integer codes -- identical across warp.sim and Newton
# (newton.JointType is an IntEnum: PRISMATIC=0, REVOLUTE=1, FIXED=3, FREE=4).
# Hardcoded so that reading them does NOT force the newton (pxr) import; the
# builder stores IntEnum values that compare == to these plain ints.
JOINT_PRISMATIC = 0
JOINT_REVOLUTE = 1
JOINT_FIXED = 3
JOINT_FREE = 4

_BACKEND = None


def _backend():
    """Import Newton once, after any Isaac application has started."""
    global _BACKEND
    if _BACKEND is None:
        try:
            import newton
        except ImportError as exc:
            raise ImportError(
                "fabrics-sim requires Newton and usd-core with Warp >= 1.10. "
                "Install the package dependencies; legacy warp.sim is unsupported."
            ) from exc
        _BACKEND = newton
    return _BACKEND


def ModelBuilder(*args, **kwargs):
    """Construct a Newton model builder without an eager PXR import."""
    return _backend().ModelBuilder(*args, **kwargs)


def Mesh(*args, **kwargs):
    """Construct a Newton mesh."""
    return _backend().Mesh(*args, **kwargs)


def parse_urdf(filename, builder, xform, **kwargs):
    """Import a URDF into a Newton builder."""
    builder.add_urdf(filename, xform=xform, **kwargs)


# Warp kernel-compatible constants (wp.constant).
# Integer values are identical across warp.sim and Newton.
WP_JOINT_REVOLUTE = wp.constant(1)
WP_JOINT_FIXED = wp.constant(3)
WP_JOINT_PRISMATIC = wp.constant(0)
WP_JOINT_FREE = wp.constant(4)
