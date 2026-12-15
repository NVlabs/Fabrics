"""Tree pins, the robot tree table and the package readers that resolve files in its trees."""

import argparse
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from fabrics_sim.utils import path_utils, robot_trees
from fabrics_sim.utils.path_utils import (
    get_object_mesh_path,
    get_object_urdf_path,
    get_robot_physics_profile_path,
    get_root_path,
    writable_models_directory,
)
from fabrics_sim.utils.robot_trees import (
    clear_fetched_trees,
    parse_pin,
    robot_tree_pins,
    tree_dir,
)

COMMIT = "0123456789abcdef0123456789abcdef01234567"
PIN = f"hf://datasets/nvidia/dex-assets@{COMMIT}/robots/franka"


def test_a_pin_splits_into_dataset_commit_and_folder() -> None:
    assert parse_pin(PIN) == ("nvidia/dex-assets", COMMIT, "robots/franka")


@pytest.mark.parametrize(
    "root",
    [
        "hf://datasets/nvidia/dex-assets@main/robots/franka",
        f"hf://datasets/nvidia/dex-assets@{COMMIT[:12]}/robots/franka",
        f"hf://datasets/nvidia/dex-assets@{COMMIT.upper()}/robots/franka",
        "hf://datasets/nvidia/dex-assets/robots/franka",
        f"hf://models/nvidia/dex-assets@{COMMIT}/robots/franka",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/robots/franka/",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/robots//franka",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/robots/../franka",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/./robots/franka",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/robots\\franka",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/robots/franka\n",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/robots/franka?token=SECRET",
        f"hf://datasets/nvidia/dex-assets@{COMMIT}/robots/franka#SECRET",
        f"hf://user:SECRET@datasets/nvidia/dex-assets@{COMMIT}/robots/franka",
        f"swift://dex-assets/robots/franka@{COMMIT}",
    ],
)
def test_a_malformed_pin_is_refused_without_echoing_it(root: str) -> None:
    with pytest.raises(ValueError, match="an asset pin must be") as error:
        parse_pin(root)
    assert "SECRET" not in str(error.value)
    assert "franka" not in str(error.value)


def test_a_pin_that_is_not_a_string_is_refused() -> None:
    with pytest.raises(ValueError, match="an asset pin must be"):
        parse_pin({"root": PIN})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("", "expected a mapping of tree name to pin"),
        ("[]\n", "expected a mapping of tree name to pin"),
        (f"franka:\n  root: {PIN}\n", "franka: an asset pin must be"),
        (f"franka: {PIN}/v1/../x\n", "franka: an asset pin must be"),
        ("franka: hf://datasets/nvidia/dex-assets@main/robots/franka\n", "franka: an asset pin"),
    ],
)
def test_a_malformed_table_fails_naming_the_tree(tmp_path: Path, body: str, message: str) -> None:
    table = tmp_path / "robot_trees.yaml"
    table.write_text(body)
    with pytest.raises(ValueError, match=message):
        robot_tree_pins(table)


def test_the_table_pins_each_tree_a_robot_config_reads_and_the_world_objects() -> None:
    configs = sorted(Path(get_root_path(), "robot_configs").glob("*.yaml"))
    assert configs
    read = {yaml.safe_load(config.read_text())["robot"]["asset_tree"] for config in configs}
    assert set(robot_tree_pins()) == read | {"fabrics_objects"}


def test_release_trees_use_public_roots() -> None:
    pins = robot_tree_pins()
    release_trees = {"droid", "franka", "kuka_allegro", "rizon4s_sharpa", "fabrics_objects"}
    assert set(pins) == release_trees
    for tree, root in pins.items():
        repo_id, _, folder = parse_pin(root)
        assert repo_id == "nvidia/dex-assets"
        assert folder.split("/")[1] == tree


@pytest.fixture
def snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, str]]]:
    """Serve ``snapshot_download`` from ``tmp_path``, recording each request; clears the cache."""
    requests: list[dict[str, str]] = []

    def snapshot_download(repo_id: str, **kwargs: str) -> str:
        requests.append({"repo_id": repo_id, **kwargs})
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(robot_trees, "snapshot_download", snapshot_download)
    clear_fetched_trees()
    yield requests
    clear_fetched_trees()


def test_tree_dir_fetches_a_memoized_folder_again_once_the_cache_lost_it(
    tmp_path: Path, snapshots: list[dict[str, str]]
) -> None:
    folder = tmp_path / "snapshot" / "robots" / "franka"
    folder.mkdir(parents=True)
    (folder / "franka.urdf").write_text("<robot name='franka'/>")
    assert tree_dir(PIN) == folder
    shutil.rmtree(tmp_path / "snapshot")
    with pytest.raises(ValueError, match="holds no file"):
        tree_dir(PIN)
    assert len(snapshots) == 2


def test_tree_dir_fetches_only_the_pinned_folder_at_its_commit(
    tmp_path: Path, snapshots: list[dict[str, str]]
) -> None:
    folder = tmp_path / "snapshot" / "robots" / "franka"
    folder.mkdir(parents=True)
    (folder / "franka.urdf").write_text("<robot name='franka'/>")
    assert tree_dir(PIN) == folder
    assert tree_dir(PIN) == folder
    assert snapshots == [
        {
            "repo_id": "nvidia/dex-assets",
            "repo_type": "dataset",
            "revision": COMMIT,
            "allow_patterns": "robots/franka/*",
        }
    ]


def test_tree_dir_refuses_a_folder_with_no_file_at_the_commit(
    tmp_path: Path, snapshots: list[dict[str, str]]
) -> None:
    (tmp_path / "snapshot" / "robots").mkdir(parents=True)
    with pytest.raises(ValueError, match=f"robots/franka holds no file at commit {COMMIT}"):
        tree_dir(PIN)


@pytest.fixture
def trees(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Resolve each tree name to ``tmp_path/<name>``, as ``robot_tree_root`` would its folder."""
    monkeypatch.setattr(path_utils, "robot_tree_root", lambda tree: tmp_path / tree)
    return tmp_path


def test_object_paths_use_the_tree_layout(trees: Path) -> None:
    objects = trees / "fabrics_objects"
    (objects / "meshes").mkdir(parents=True)
    (objects / "meshes.yaml").write_text("sphere: meshes/shape.obj\n")
    assert Path(get_object_mesh_path("sphere")) == objects / "meshes/shape.obj"
    assert Path(get_object_urdf_path("sphere")) == objects / "urdf/sphere/sphere.urdf"


def test_physics_profiles_follow_the_named_robot_in_its_tree(trees: Path) -> None:
    shared = trees / "robots" / "USD" / "shared"
    shared.mkdir(parents=True)
    for name in ("droid_physics", "droid_fr3_physics", "droid_fr3_physics_high_pd", "base"):
        (shared / f"{name}.usd").write_text("#usda 1.0\n")
    path, name = get_robot_physics_profile_path("robots", "shared", "droid_fr3_fabric", "base")
    assert (Path(path), name) == (shared / "droid_fr3_physics.usd", "droid_fr3_physics")
    high_path, high_name = get_robot_physics_profile_path(
        "robots", "shared", "droid_fr3_fabric", "base", prefer_high_pd=True
    )
    assert (Path(high_path), high_name) == (
        shared / "droid_fr3_physics_high_pd.usd",
        "droid_fr3_physics_high_pd",
    )
    for name in ("droid_fr3_physics", "droid_fr3_physics_high_pd"):
        (shared / f"{name}.usd").unlink()
    fallback_path, fallback_name = get_robot_physics_profile_path(
        "robots", "shared", "droid_fr3_fabric", "base", prefer_high_pd=True
    )
    assert (Path(fallback_path), fallback_name) == (shared / "base.usd", "base")


@pytest.fixture
def hub_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The Hugging Face cache pointed at an empty per-test directory."""
    path = tmp_path / "hub"
    path.mkdir()
    monkeypatch.setattr(path_utils, "HF_HUB_CACHE", str(path))
    return path


def test_regeneration_requires_a_copy_outside_the_hugging_face_cache(
    hub_cache: Path, tmp_path: Path
) -> None:
    snapshot = hub_cache / "datasets--nvidia--dex-assets" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    with pytest.raises(argparse.ArgumentTypeError, match="out of the Hugging Face cache"):
        writable_models_directory(str(snapshot))
    alias = tmp_path / "cache-link"
    alias.symlink_to(snapshot, target_is_directory=True)
    with pytest.raises(argparse.ArgumentTypeError, match="out of the Hugging Face cache"):
        writable_models_directory(str(alias))
    copy = tmp_path / "working-copy"
    copy.mkdir()
    assert writable_models_directory(str(copy)) == copy.resolve()


@pytest.mark.parametrize(
    ("invalid_path", "message"),
    [
        ("missing", "cannot access models directory"),
        ("file", "not a directory"),
        ("hub", "copy the asset tree out of the Hugging Face cache"),
        ("loop", "cannot access models directory"),
    ],
)
def test_models_directory_parser_reports_the_validation_reason(
    tmp_path: Path,
    hub_cache: Path,
    capsys: pytest.CaptureFixture[str],
    invalid_path: str,
    message: str,
) -> None:
    (tmp_path / "file").write_text("not a directory")
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--models-dir", str(tmp_path / invalid_path)])
    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert message in diagnostic
    assert str(tmp_path / invalid_path) in diagnostic
