"""The converter restates URDF mass properties onto the imported bodies.

The Isaac >= 6.0 importer diagonalizes inertia and stores the conjugate of the
rotation PhysX loads, so the tensor the engine sees is not the URDF's. The
pre-6.0 importer honoured the URDF exactly via an option the 6.0 config no
longer exposes, so the converter has to restate the tensor itself.
"""

import os
import sys

import numpy as np
from pxr import Usd, UsdPhysics

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
)

from urdf_mass_props import load_urdf_mass_properties, loaded_inertia_tensor  # noqa: E402
from urdf_to_usd import apply_urdf_mass_properties  # noqa: E402

# Off-diagonal terms so the tensor has a genuinely non-identity principal frame:
# an axis-aligned tensor would pass even under a conjugated rotation.
_URDF = """<?xml version="1.0"?>
<robot name="probe">
  <link name="link1">
    <inertial>
      <mass value="2.5"/>
      <inertia ixx="0.030" ixy="0.004" ixz="0.002"
               iyy="0.020" iyz="0.003" izz="0.010"/>
    </inertial>
  </link>
</robot>
"""


def _urdf(tmp_path) -> str:
    path = tmp_path / "probe.urdf"
    path.write_text(_URDF)
    return str(path)


def _stage_with_body(name: str = "link1") -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.RigidBodyAPI.Apply(stage.DefinePrim(f"/robot/{name}", "Xform"))
    return stage


def _authored_tensor(prim) -> np.ndarray:
    api = UsdPhysics.MassAPI(prim)
    quat = api.GetPrincipalAxesAttr().Get()
    imaginary = quat.GetImaginary()
    return loaded_inertia_tensor(
        list(api.GetDiagonalInertiaAttr().Get()),
        (quat.GetReal(), imaginary[0], imaginary[1], imaginary[2]),
    )


def test_body_loads_the_urdf_tensor(tmp_path):
    stage = _stage_with_body()
    urdf_path = _urdf(tmp_path)
    assert apply_urdf_mass_properties(stage, urdf_path) == 1

    prim = stage.GetPrimAtPath("/robot/link1")
    expected = load_urdf_mass_properties(urdf_path)["link1"].tensor
    assert np.allclose(_authored_tensor(prim), expected, atol=1e-9)
    assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == 2.5


def test_conjugated_axes_would_not_match(tmp_path):
    # Guards the guard: the same diagonal under the conjugate rotation loads a
    # different tensor, which is exactly the importer defect being corrected.
    stage = _stage_with_body()
    urdf_path = _urdf(tmp_path)
    apply_urdf_mass_properties(stage, urdf_path)

    api = UsdPhysics.MassAPI(stage.GetPrimAtPath("/robot/link1"))
    quat = api.GetPrincipalAxesAttr().Get()
    imaginary = quat.GetImaginary()
    conjugated = loaded_inertia_tensor(
        list(api.GetDiagonalInertiaAttr().Get()),
        (quat.GetReal(), -imaginary[0], -imaginary[1], -imaginary[2]),
    )
    expected = load_urdf_mass_properties(urdf_path)["link1"].tensor
    assert not np.allclose(conjugated, expected, atol=1e-6)


def test_bodies_absent_from_the_urdf_are_left_alone(tmp_path):
    stage = _stage_with_body(name="not_in_urdf")
    assert apply_urdf_mass_properties(stage, _urdf(tmp_path)) == 0
    assert (
        not UsdPhysics.MassAPI(stage.GetPrimAtPath("/robot/not_in_urdf"))
        .GetMassAttr()
        .HasAuthoredValue()
    )
