"""Inertia is stored in the orientation PhysX actually loads.

PhysX reads ``physics:principalAxes`` as ``I = R * D * R^T``. Storing the
conjugate rotation keeps the principal values intact while loading a genuinely
different tensor, so any check based on eigenvalue multisets is blind to it —
which is how a robot shipped with 24 of 50 bodies mis-oriented.
"""

import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fabrics_sim.utils.robot_trees import robot_tree_root

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
)

from urdf_mass_props import (  # noqa: E402
    LinkMassProps,
    inertia_matches,
    load_urdf_mass_properties,
    loaded_inertia_tensor,
    principal_axes_form,
)

_RIZON_URDF = "urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres.urdf"


def _props(tensor: np.ndarray) -> LinkMassProps:
    eigenvalues = tuple(float(v) for v in np.linalg.eigvalsh(tensor))
    return LinkMassProps(
        mass=1.0,
        diagonal=(float(tensor[0, 0]), float(tensor[1, 1]), float(tensor[2, 2])),
        eigenvalues=eigenvalues,
        tensor=tensor,
    )


def _tilted_tensor() -> np.ndarray:
    rotation = Rotation.from_euler("xyz", [0.3, -0.7, 1.1]).as_matrix()
    return rotation @ np.diag([0.03, 0.02, 0.005]) @ rotation.T


def test_principal_axes_form_reproduces_the_tensor_under_physx_convention():
    tensor = _tilted_tensor()
    diagonal, quaternion = principal_axes_form(_props(tensor))

    assert np.allclose(loaded_inertia_tensor(diagonal, quaternion), tensor, atol=1e-12)


def test_principal_axes_form_returns_a_proper_rotation():
    diagonal, quaternion = principal_axes_form(_props(_tilted_tensor()))
    w, x, y, z = quaternion

    matrix = Rotation.from_quat([x, y, z, w]).as_matrix()
    assert np.isclose(np.linalg.det(matrix), 1.0)
    assert np.isclose(np.linalg.norm(quaternion), 1.0)
    assert all(value > 0.0 for value in diagonal)


def test_conjugated_principal_axes_are_rejected():
    """The exact defect: same principal values, conjugate rotation."""
    props = _props(_tilted_tensor())
    diagonal, quaternion = principal_axes_form(props)
    w, x, y, z = quaternion
    conjugate = (w, -x, -y, -z)

    assert inertia_matches(diagonal, quaternion, props)
    assert not inertia_matches(diagonal, conjugate, props)
    # Eigenvalues are rotation invariant, so they cannot tell the two apart.
    assert np.allclose(
        np.sort(np.linalg.eigvalsh(loaded_inertia_tensor(diagonal, conjugate))),
        np.sort(np.asarray(props.eigenvalues)),
    )


def test_axis_aligned_tensor_needs_no_rotation():
    tensor = np.diag([0.03, 0.02, 0.005])
    props = _props(tensor)

    assert inertia_matches(
        (0.005, 0.02, 0.03), (1.0, 0.0, 0.0, 0.0), _props(np.diag([0.005, 0.02, 0.03]))
    )
    assert not inertia_matches(
        props.diagonal, (1.0, 0.0, 0.0, 0.0), _props(np.diag([0.02, 0.03, 0.005]))
    )


@pytest.mark.parametrize("link", ["link1", "link2", "link4", "right_hand_C_MC"])
def test_urdf_links_round_trip(link):
    """Links the importer mis-oriented must survive the round trip exactly."""
    props = load_urdf_mass_properties(str(robot_tree_root("rizon4s_sharpa") / _RIZON_URDF))[link]
    diagonal, quaternion = principal_axes_form(props)

    loaded = loaded_inertia_tensor(diagonal, quaternion)
    scale = max(float(np.abs(props.tensor).max()), 1e-12)
    assert np.abs(loaded - props.tensor).max() <= 1e-6 * scale
