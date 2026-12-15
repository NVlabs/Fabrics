"""Parser normalization preserves the authored USD and live stage."""

from pathlib import Path

import pytest
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.prod.import_usd import _open_stage_with_session_variants, parse_usd_annotated


def _stage(path: Path) -> Usd.Stage:
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
    return stage


def test_legacy_builder_has_clear_migration_error() -> None:
    with pytest.raises(TypeError, match="Newton ModelBuilder.*legacy warp.sim is unsupported"):
        parse_usd_annotated("unused.usd", object(), wp.transform_identity())


def test_missing_newton_has_clear_dependency_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from fabrics_sim.utils import warp_compat

    monkeypatch.setattr(warp_compat, "_BACKEND", None)
    monkeypatch.setitem(sys.modules, "newton", None)
    with pytest.raises(ImportError, match="requires Newton and usd-core"):
        warp_compat.ModelBuilder()


def test_missing_pxr_names_usd_core(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "pxr", None)
    with pytest.raises(ImportError, match=r"robot\.usd requires the pxr module from usd-core"):
        _open_stage_with_session_variants("robot.usd")


def test_absent_variant_set_does_not_invalidate_flat_asset(tmp_path: Path) -> None:
    path = tmp_path / "flat.usda"
    live = _stage(path)
    live.GetRootLayer().Save()
    before = live.GetRootLayer().ExportToString()
    parsed = _open_stage_with_session_variants(path, default_base_fixture_variant="floating")
    assert not parsed.GetDefaultPrim().GetVariantSets().HasVariantSet("baseFixture")
    assert live.GetRootLayer().ExportToString() == before


@pytest.mark.parametrize(
    "selection,expected_mass", [(None, 1.0), ("floating", 1.0), ("fixed", 2.0)]
)
def test_parser_metadata_and_gravity_model_share_effective_variants(
    tmp_path: Path, selection: str | None, expected_mass: float
) -> None:
    from fabrics_sim.prod.kinematics import Kinematics

    path = tmp_path / "variant_inertials.usda"
    live = _stage(path)
    UsdGeom.SetStageUpAxis(live, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(live, 1.0)
    base = UsdGeom.Xform.Define(live, "/robot/base").GetPrim()
    tip = UsdGeom.Xform.Define(live, "/robot/tip").GetPrim()
    for body in (base, tip):
        UsdPhysics.RigidBodyAPI.Apply(body)
        mass = UsdPhysics.MassAPI.Apply(body)
        if body == base:
            mass.CreateMassAttr(1.0)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1.0))
    UsdPhysics.ArticulationRootAPI.Apply(base)
    hinge = UsdPhysics.RevoluteJoint.Define(live, "/robot/hinge")
    hinge.CreateBody0Rel().SetTargets([base.GetPath()])
    hinge.CreateBody1Rel().SetTargets([tip.GetPath()])
    hinge.CreateAxisAttr("Z")
    hinge.CreateLowerLimitAttr(-90.0)
    hinge.CreateUpperLimitAttr(90.0)
    variants = live.GetDefaultPrim().GetVariantSets().AddVariantSet("baseFixture")
    for name, mass in (("floating", 1.0), ("fixed", 2.0)):
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            UsdPhysics.MassAPI(tip).CreateMassAttr(mass)
            marker = UsdGeom.Xform.Define(live, f"/robot/tip/{name}_marker")
            marker.GetPrim().CreateAttribute("fabrics:offsetFrame", Sdf.ValueTypeNames.Bool).Set(
                True
            )
            marker.AddTranslateOp().Set(Gf.Vec3d(mass, 0, 0))
    variants.SetVariantSelection("fixed")
    live.GetRootLayer().Save()
    before = live.GetRootLayer().ExportToString()

    kin = Kinematics(
        str(path),
        1,
        thread_across_links=True,
        device="cpu",
        usd_variants=None if selection is None else {"baseFixture": selection},
    )
    tip_idx = kin.link_index_map["tip"]
    assert kin.builder.body_mass[tip_idx] == pytest.approx(expected_mass)
    assert kin.model.body_mass.numpy()[tip_idx] == pytest.approx(expected_mass)
    expected_selection = selection or "floating"
    assert f"{expected_selection}_marker" in kin.link_index_map
    assert len(kin.link_index_map) == 3
    assert kin.urdf_info.usd_variants["baseFixture"] == expected_selection
    assert variants.GetVariantSelection() == "fixed"
    assert live.GetRootLayer().ExportToString() == before

    from fabrics_sim.visualization.gravity_compensator import GravityCompensator

    gravity = GravityCompensator(
        str(path),
        1,
        ["hinge"],
        device="cpu",
        base_fixture_variant=selection,
        compensated_joint_regex="hinge",
    )
    assert gravity._body_mass[gravity._kin.link_index_map["tip"]].item() == pytest.approx(
        expected_mass
    )


@pytest.mark.parametrize("selection", [{"hands": "none"}, {"baseFixture": "floating"}])
def test_explicit_missing_variant_set_is_rejected(
    tmp_path: Path, selection: dict[str, str]
) -> None:
    path = tmp_path / "flat.usda"
    live = _stage(path)
    live.GetRootLayer().Save()
    with pytest.raises(ValueError, match="has no variant set"):
        _open_stage_with_session_variants(path, selection)


def test_variant_selection_requires_a_default_prim(tmp_path: Path) -> None:
    path = tmp_path / "no_default.usda"
    live = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(live, "/robot")
    live.GetRootLayer().Save()
    with pytest.raises(ValueError, match="default prim"):
        _open_stage_with_session_variants(path, {"hands": "none"})


@pytest.mark.parametrize("selection", ["invalid", ""])
def test_existing_variant_set_rejects_invalid_selection(tmp_path: Path, selection: str) -> None:
    path = tmp_path / "variants.usda"
    live = _stage(path)
    variants = live.GetDefaultPrim().GetVariantSets().AddVariantSet("baseFixture")
    variants.AddVariant("fixed")
    variants.SetVariantSelection("fixed")
    live.GetRootLayer().Save()
    with pytest.raises(ValueError, match="has no baseFixture variant"):
        _open_stage_with_session_variants(path, {"baseFixture": selection})
    assert variants.GetVariantSelection() == "fixed"


@pytest.mark.parametrize(
    "selections,expected", [(None, "floating"), ({"baseFixture": "fixed"}, "fixed")]
)
def test_parser_fixture_default_preserves_explicit_selection_and_live_stage(
    tmp_path: Path, selections: dict[str, str] | None, expected: str
) -> None:
    path = tmp_path / "variants.usda"
    live = _stage(path)
    variants = live.GetDefaultPrim().GetVariantSets().AddVariantSet("baseFixture")
    variants.AddVariant("fixed")
    variants.AddVariant("floating")
    variants.SetVariantSelection("fixed")
    live.GetRootLayer().Save()
    parsed = _open_stage_with_session_variants(
        path, selections, default_base_fixture_variant="floating"
    )
    assert parsed.GetDefaultPrim().GetVariantSet("baseFixture").GetVariantSelection() == expected
    assert variants.GetVariantSelection() == "fixed"


def test_newton_world_joint_root_imports_each_body_once(tmp_path: Path) -> None:
    newton = pytest.importorskip("newton", exc_type=ImportError)
    path = tmp_path / "robot.usda"
    live = _stage(path)
    for body_path in ("/robot/Geometry/base", "/robot/Geometry/base/tip"):
        body = UsdGeom.Xform.Define(live, body_path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0))

    pin = UsdPhysics.FixedJoint.Define(live, "/robot/world_joint")
    pin.CreateBody1Rel().SetTargets(["/robot/Geometry/base"])
    UsdPhysics.ArticulationRootAPI.Apply(pin.GetPrim())
    hinge = UsdPhysics.RevoluteJoint.Define(live, "/robot/hinge")
    hinge.CreateBody0Rel().SetTargets(["/robot/Geometry/base"])
    hinge.CreateBody1Rel().SetTargets(["/robot/Geometry/base/tip"])
    hinge.CreateAxisAttr("Z")
    hinge.CreateLowerLimitAttr(-90.0)
    hinge.CreateUpperLimitAttr(90.0)
    live.GetRootLayer().Save()
    before = live.GetRootLayer().ExportToString()

    builder = newton.ModelBuilder()
    info = parse_usd_annotated(
        str(path), builder, wp.transform_identity(), include_collisions=False
    )
    assert sorted(info.link_index_map) == ["base", "tip"]
    assert info.cspace_names == ["hinge"]
    assert len(builder.body_label) == 2
    assert pin.GetPrim().HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not live.GetPrimAtPath("/robot/Geometry/base").HasAPI(UsdPhysics.ArticulationRootAPI)
    assert live.GetRootLayer().ExportToString() == before
