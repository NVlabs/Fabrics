"""Published USD dependencies stay inside their pinned asset tree."""

import os
from pathlib import Path, PureWindowsPath

from pxr import Sdf, UsdUtils

from fabrics_sim.utils.robot_trees import robot_tree_pins, robot_tree_root

# Isaac Sim supplies this shader through its MDL resolver search path.
_RUNTIME_ASSETS = {"OmniPBR.mdl"}


def test_usd_dependencies_are_portable() -> None:
    for tree in robot_tree_pins():
        root = robot_tree_root(tree)
        paths = sorted(
            path for path in root.rglob("*") if path.suffix in {".usd", ".usda", ".usdc", ".usdz"}
        )
        if tree != "fabrics_objects":
            assert paths, f"No USD assets in {tree}"
        for path in paths:
            _assert_usd_dependencies_are_portable(path, root)


def _assert_usd_dependencies_are_portable(usd_path: Path, root: Path) -> None:
    assert Sdf.Layer.FindOrOpen(str(usd_path)) is not None
    params = UsdUtils.ExtractExternalReferencesParams()
    # Inspect authored UDIM templates, not resolver-expanded absolute tile paths.
    params.SetResolveUdimPaths(False)
    groups = UsdUtils.ExtractExternalReferences(str(usd_path), params)
    for dependencies in groups:
        for asset_path in dependencies:
            if asset_path in _RUNTIME_ASSETS:
                continue
            assert not Path(asset_path).is_absolute(), asset_path
            assert not PureWindowsPath(asset_path).drive, asset_path
            assert "://" not in asset_path, asset_path
            target = usd_path.parent / asset_path
            if "<UDIM>" in asset_path:
                files = list(target.parent.glob(target.name.replace("<UDIM>", "[0-9]" * 4)))
                assert files, f"No UDIM tiles for {asset_path}"
            else:
                files = [target]
            for file in files:
                assert file.is_file(), f"{usd_path}: missing dependency: {asset_path}"
                # Lexical: the Hugging Face cache links every tree file to a blob outside the tree.
                assert Path(os.path.normpath(file)).is_relative_to(root), (
                    f"{usd_path}: {asset_path}"
                )
