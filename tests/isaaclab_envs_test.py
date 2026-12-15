"""Articulation discovery must use the supplied USD stage without a Kit singleton."""

import sys
from types import SimpleNamespace

import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from fabrics_sim.visualization.isaaclab_envs import (
    articulation_root_paths,
    articulation_root_suffix,
    replicate_cloned_env_physics,
)


def test_articulation_discovery_is_isolated_between_stages() -> None:
    stages = [Usd.Stage.CreateInMemory(), Usd.Stage.CreateInMemory()]
    for stage, name in zip(stages, ("base", "world_joint"), strict=True):
        UsdGeom.Xform.Define(stage, "/robot")
        body = UsdGeom.Xform.Define(stage, f"/robot/{name}").GetPrim()
        UsdPhysics.ArticulationRootAPI.Apply(body)
        inactive = UsdGeom.Xform.Define(stage, "/robot/inactive").GetPrim()
        UsdPhysics.ArticulationRootAPI.Apply(inactive)
        inactive.SetActive(False)

    assert articulation_root_paths(stages[0], "/robot") == ["/robot/base"]
    assert articulation_root_suffix(stages[1], "/robot") == ("/world_joint", "/robot/world_joint")


def test_articulation_discovery_rejects_missing_robot() -> None:
    with pytest.raises(ValueError, match="Invalid robot prim"):
        articulation_root_paths(Usd.Stage.CreateInMemory(), "/missing")


def test_articulation_suffix_rejects_ambiguous_roots() -> None:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/robot")
    for name in ("base", "other"):
        UsdPhysics.ArticulationRootAPI.Apply(
            UsdGeom.Xform.Define(stage, f"/robot/{name}").GetPrim()
        )
    with pytest.raises(RuntimeError, match="expected one articulation root"):
        articulation_root_suffix(stage, "/robot")


@pytest.mark.parametrize("active", [True, False])
def test_replication_reuses_published_plan(monkeypatch, active):
    plan = object()
    dispatched = []
    # New Isaac Lab permits exactly one plan per simulation lifecycle.
    monkeypatch.setitem(
        sys.modules,
        "isaaclab",
        SimpleNamespace(cloner=SimpleNamespace(replicate=dispatched.append)),
    )
    sim = SimpleNamespace(get_clone_plan=lambda: plan if active else object())
    env_info = SimpleNamespace(clone_plan=plan)
    if active:
        assert replicate_cloned_env_physics(sim, env_info) is plan
        assert dispatched == [plan]
    else:
        with pytest.raises(RuntimeError, match="active clone plan"):
            replicate_cloned_env_physics(sim, env_info)
        assert not dispatched


def test_single_env_plan_uses_asset_manifest_and_publishes_once(monkeypatch):
    from fabrics_sim.utils.isaaclab_launcher import publish_single_env_clone_plan

    plan = object()
    assets = [object(), object()]
    sim = SimpleNamespace(get_clone_plan=lambda: plan)

    def clone_plan_from_env_0(clone_cfg, asset_cfgs, num_envs, env_spacing):
        assert isinstance(clone_cfg, SimpleNamespace)
        assert asset_cfgs is assets
        assert num_envs == 1
        assert env_spacing == 2.5
        return plan

    monkeypatch.setitem(
        sys.modules,
        "isaaclab.cloner",
        SimpleNamespace(CloneCfg=SimpleNamespace, clone_plan_from_env_0=clone_plan_from_env_0),
    )
    assert publish_single_env_clone_plan(sim, assets, env_spacing=2.5) is plan
