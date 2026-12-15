"""Base-fixture roots stay unambiguous with Newton's derived schemas loaded."""

import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from scripts.urdf_to_usd import author_base_fixture_variants


@pytest.mark.parametrize("fixed_root_mode", ("link", "joint"))
def test_base_fixture_removes_inherited_articulation_root(fixed_root_mode: str) -> None:
    pytest.importorskip("newton_usd_schemas")
    payload = Usd.Stage.CreateInMemory()
    payload.SetDefaultPrim(UsdGeom.Xform.Define(payload, "/robot").GetPrim())
    base = UsdGeom.Xform.Define(payload, "/robot/base").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    base.AddAppliedSchema("NewtonArticulationRootAPI")
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    root.GetPayloads().AddPayload(payload.GetRootLayer().identifier, "/robot")
    stage.SetDefaultPrim(root)
    base = stage.GetPrimAtPath("/robot/base")

    author_base_fixture_variants(stage, True, fixed_root_mode=fixed_root_mode)

    for variant in ("fixed", "floating"):
        root.GetVariantSet("baseFixture").SetVariantSelection(variant)
        expected = "/robot/base"
        if variant == "fixed" and fixed_root_mode == "joint":
            expected = "/robot/base_fixture_world_joint"
            assert "NewtonArticulationRootAPI" not in base.GetAppliedSchemas()
        roots = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        assert roots == [expected]
