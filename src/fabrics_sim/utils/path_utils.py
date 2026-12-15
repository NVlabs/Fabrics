# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Resolve package resources and files in the pinned asset trees."""

import argparse
import os
from pathlib import Path

import yaml
from huggingface_hub.constants import HF_HUB_CACHE

from fabrics_sim.utils.robot_trees import robot_tree_root


def get_module_path():
    path = os.path.dirname(__file__)
    return path


def get_root_path():
    path = os.path.dirname(get_module_path())
    return path


def get_params_path():
    root_path = get_root_path()
    path = os.path.join(root_path, "fabric_params")

    return path


def get_robot_config_path(config_filename):
    root_path = get_root_path()
    path = os.path.join(root_path, "robot_configs", config_filename)

    return path


def writable_models_directory(value: str) -> Path:
    """Validate a regeneration workspace outside the Hugging Face cache, whose files are shared.

    An argparse ``type``: argparse prints an ``ArgumentTypeError``'s text but replaces a
    ``ValueError``'s with a generic "invalid value".

    Raises:
        argparse.ArgumentTypeError: If the directory cannot be resolved, is not a directory, or is
            inside the Hugging Face cache.
    """
    try:
        directory = Path(value).expanduser().resolve(strict=True)
    # Python 3.12 raises RuntimeError, not OSError, on a symlink loop.
    except (OSError, RuntimeError) as error:
        raise argparse.ArgumentTypeError(
            f"cannot access models directory {value!r}: {error}"
        ) from error
    if not directory.is_dir():
        raise argparse.ArgumentTypeError(f"models directory is not a directory: {directory}")
    if directory.is_relative_to(Path(HF_HUB_CACHE).resolve()):
        raise argparse.ArgumentTypeError(
            f"copy the asset tree out of the Hugging Face cache before regenerating: {directory}"
        )
    return directory


def get_urdf_path(tree: str, urdf_name: str | None = None) -> str:
    """Return a URDF in the pinned robot tree's same-named URDF directory."""
    if urdf_name is None:
        urdf_name = tree + ".urdf"
    return str(robot_tree_root(tree) / "urdf" / tree / urdf_name)


def get_robot_urdf_path(tree: str, robot_dir_name: str, robot_name: str) -> str:
    """Return a named URDF from the pinned robot tree."""
    return str(robot_tree_root(tree) / "urdf" / robot_dir_name / (robot_name + ".urdf"))


def get_robot_usd_path(tree: str, robot_dir_name: str, robot_name: str) -> str:
    """Return a named USD from the pinned robot tree."""
    return str(robot_tree_root(tree) / "USD" / robot_dir_name / (robot_name + ".usd"))


def get_object_urdf_path(object_name: str) -> str:
    """Return a primitive URDF from the pinned fabrics_objects tree."""
    return str(robot_tree_root("fabrics_objects") / "urdf" / object_name / (object_name + ".urdf"))


def get_robot_physics_profile_path(
    tree: str,
    robot_dir_name: str,
    fabric_name: str,
    fallback_name: str,
    prefer_high_pd: bool = False,
) -> tuple[str, str]:
    """The robot's physics profile USD, named after its fabric profile, as (path, name).

    A robot's profiles share a prefix (<prefix>_fabric.usd, <prefix>_physics.usd), which keeps
    robots that share a USD dir apart (droid and droid_fr3). With prefer_high_pd the
    <prefix>_physics_high_pd.usd profile wins where one exists. Without a physics profile the
    fallback_name asset (the viz or base USD) is returned.
    """
    if not fabric_name.endswith("_fabric"):
        raise ValueError(f"expected a <prefix>_fabric USD name, got {fabric_name!r}")
    prefix = fabric_name.removesuffix("_fabric")
    names = [f"{prefix}_physics"]
    if prefer_high_pd:
        names.insert(0, f"{prefix}_physics_high_pd")
    for name in names:
        path = get_robot_usd_path(tree, robot_dir_name, name)
        if os.path.exists(path):
            return path, name
    return get_robot_usd_path(tree, robot_dir_name, fallback_name), fallback_name


def get_object_mesh_path(object_name: str) -> str:
    """Resolve a YAML world type directly to its collision mesh."""
    directory = robot_tree_root("fabrics_objects")
    with open(os.path.join(directory, "meshes.yaml"), encoding="utf-8") as stream:
        meshes = yaml.safe_load(stream)
    return os.path.join(directory, meshes[object_name])


def get_world_path(world_name):
    root_path = get_root_path()
    path = os.path.join(root_path, "worlds/" + world_name + ".yaml")

    return path
