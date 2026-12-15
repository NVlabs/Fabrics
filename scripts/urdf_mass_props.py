"""Per-link mass and inertia read from a URDF, in the form USD stores them.

Shared by the converter, the inertia fixer and the USD verifier: per-link mass
and the full inertia tensor from the URDF. The Isaac >= 6.0 importer diagonalizes inertia to
principal axes, storing a diagonal plus a rotation, so a USD's diagonal alone
says nothing — it is a reordering of the URDF eigenvalues under some rotation.

Comparisons therefore reconstruct the tensor the physics engine will actually
load. PhysX reads physics:principalAxes as ``I = R * D * R^T`` (confirmed by
measuring torque -> angular acceleration on a body with a known non-identity
principal-axes quaternion), so an inertia rotated by the conjugate of the
intended rotation loads a genuinely different tensor while keeping the same
principal values. Eigenvalue-multiset comparison is rotation invariant and
cannot see that error.
"""

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

FABRICS_SIM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class LinkMassProps:
    mass: float
    diagonal: tuple[float, float, float]
    eigenvalues: tuple[float, float, float]  # ascending
    tensor: np.ndarray  # full 3x3 inertia in the link frame


def load_urdf_mass_properties(urdf_path: str) -> dict[str, LinkMassProps]:
    """Per-link mass properties; links without an <inertial> are skipped.

    Raises:
        ValueError: A link's <inertial> frame is rotated. The tensor is read as
            expressed in the link frame, so a rotated inertial origin would
            silently invalidate every comparison built on it.
    """
    root = ET.parse(urdf_path).getroot()
    props: dict[str, LinkMassProps] = {}
    for link in root.iter("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        origin = inertial.find("origin")
        if origin is not None and any(float(v) != 0.0 for v in origin.get("rpy", "0 0 0").split()):
            raise ValueError(
                f"link {link.attrib['name']}: <inertial> frame is rotated "
                f"(rpy={origin.get('rpy')}); the tensor is read in the link frame"
            )
        mass = float(inertial.find("mass").attrib["value"])
        a = inertial.find("inertia").attrib
        tensor = np.array(
            [
                [float(a["ixx"]), float(a.get("ixy", 0.0)), float(a.get("ixz", 0.0))],
                [float(a.get("ixy", 0.0)), float(a["iyy"]), float(a.get("iyz", 0.0))],
                [float(a.get("ixz", 0.0)), float(a.get("iyz", 0.0)), float(a["izz"])],
            ]
        )
        eig = tuple(float(v) for v in np.linalg.eigvalsh(tensor))
        props[link.attrib["name"]] = LinkMassProps(
            mass=mass,
            diagonal=(float(a["ixx"]), float(a["iyy"]), float(a["izz"])),
            eigenvalues=eig,
            tensor=tensor,
        )
    return props


def principal_axes_form(
    props: LinkMassProps,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Diagonal inertia and principal-axes quaternion PhysX needs for this link.

    Args:
        props: URDF mass properties for one link.

    Returns:
        ``(diagonal, quaternion_wxyz)`` such that ``R @ diag(diagonal) @ R.T``
        reproduces the URDF tensor, where ``R`` is the quaternion's matrix.
    """
    values, axes = np.linalg.eigh(props.tensor)
    # eigh may return a reflection; principal axes must be a proper rotation.
    if np.linalg.det(axes) < 0.0:
        axes[:, 0] = -axes[:, 0]
    quat_xyzw = Rotation.from_matrix(axes).as_quat()
    diagonal = (float(values[0]), float(values[1]), float(values[2]))
    quaternion = (
        float(quat_xyzw[3]),
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
    )
    return diagonal, quaternion


def loaded_inertia_tensor(usd_diagonal, usd_principal_axes_wxyz) -> np.ndarray:
    """The tensor PhysX loads from a USD's diagonal + principal-axes pair."""
    diagonal = np.diag(np.asarray(usd_diagonal, dtype=np.float64))
    w, x, y, z = (float(v) for v in usd_principal_axes_wxyz)
    rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
    return rotation @ diagonal @ rotation.T


def inertia_matches(
    usd_diagonal, usd_principal_axes_wxyz, props: LinkMassProps, rtol: float = 1e-3
) -> bool:
    """True when the USD loads the URDF inertia tensor, orientation included."""
    loaded = loaded_inertia_tensor(usd_diagonal, usd_principal_axes_wxyz)
    scale = max(float(np.abs(props.tensor).max()), 1e-12)
    return bool(np.abs(loaded - props.tensor).max() <= rtol * scale)
