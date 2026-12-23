# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.
"""Fabrics Sim package setuptools."""

#
# References:
# * https://setuptools.pypa.io/en/latest/setuptools.html#setup-cfg-only-projects

# Third Party
import setuptools

# Environment markers are evaluated on the installing machine, so a built wheel
# and a source install declare the same requirements.
# * aarch64 (Jetson) skips torch: the Jetson images install their CUDA torch
#   build before fabrics-sim.
# * usd-core publishes aarch64 wheels only for Python >= 3.11 (usd-core 26.11+),
#   so JetPack 6 (Python 3.10) skips it. Without pxr, URDF kinematics still work
#   and USD robot profiles fail at load naming usd-core.
INSTALL_REQUIRES = [
    'torch>=2.4.0; platform_machine != "aarch64"',
    "warp-lang>=1.10.0",
    "newton>=1.1",
    'usd-core>=25.5; platform_machine != "aarch64" or python_version >= "3.11"',
    "pyyaml",
    "trimesh",
    "scipy",
    "numpy>=1.23.5",
    # Asset trees are fetched from Hugging Face datasets at commit pins (utils/robot_trees.py); the
    # datasets store payloads in Xet, which hf_xet transfers. 1.22 caches each commit's file listing
    # and refuses an incomplete snapshot offline instead of returning a partly downloaded folder.
    "huggingface_hub>=1.22",
    "hf_xet>=1.6",
]

# Optional simulator packages must come from the same tested source revision.
ISAACLAB_REVISION = "ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278"
ISAACLAB_PACKAGES = (
    "isaaclab",
    "isaaclab_isaacsim",
    "isaaclab_newton",
    "isaaclab_visualizers",
    "isaaclab_ov",
)
setuptools.setup(
    install_requires=INSTALL_REQUIRES,
    extras_require={
        "asset-tools": ["urdfpy"],
        "isaaclab": [
            f"{name} @ git+https://github.com/isaac-sim/IsaacLab.git@{ISAACLAB_REVISION}#subdirectory=source/{name}"
            for name in ISAACLAB_PACKAGES
        ],
    },
)
