# fabrics-sim primitive objects: sources

This tree holds the primitive world objects of fabrics-sim's collision-world models. Every file
is NVIDIA-authored, with no upstream source, under the NVIDIA licence of the fabrics-sim
repository's root `LICENSE` (in a published tree, the last section of `LICENSE`). Paths below are relative to the tree root.

## NVIDIA-authored assets

| Part | Files | fabrics-sim commit | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| Box, cylinder and sphere URDFs | `urdf/box/box.urdf`, `urdf/cylinder/cylinder.urdf`, `urdf/sphere/sphere.urdf` | Introduced in `9a7bc0f2` (2022-06-16) | NVIDIA CORPORATION & AFFILIATES | fabrics-sim repository licence |
| Primitive meshes | `urdf/box/meshes/box.stl` (a unit cube), `urdf/cylinder/meshes/cylinder.stl` and `urdf/sphere/meshes/sphere.stl` (written with MeshLab, as their STL headers record) | `cylinder.stl` introduced in `9a7bc0f2`; `box.stl` and `sphere.stl` in `11bbe59e` (2023-10-10) | NVIDIA CORPORATION & AFFILIATES | fabrics-sim repository licence |
| Mesh table | `meshes.yaml`, the collision mesh of each world object type | Introduced in `9960034b` (2026-10-07) | NVIDIA CORPORATION & AFFILIATES | fabrics-sim repository licence |
