<div id="asset-trees"></div>

# Asset trees

Robot URDFs, USDs and collision spheres, and the meshes of the primitive world
objects, live in **asset trees** on Hugging Face, not in this repository.
Trees released with Fabrics live in the public dataset
[`nvidia/dex-assets`](https://huggingface.co/datasets/nvidia/dex-assets). Each
tree is a folder of that dataset (`robots/franka`, `objects/fabrics_objects`),
and [`src/fabrics_sim/models/robot_trees.yaml`](../../src/fabrics_sim/models/robot_trees.yaml)
pins it by dataset, full commit and folder:

```yaml
franka: "hf://datasets/nvidia/dex-assets@<40-hex commit>/robots/franka"
```

The commit fixes the bytes, so a pin never needs a version folder or a separate
digest. A branch, tag or short revision is refused.

## How a tree is fetched

A robot configuration names its `asset_tree`. Code resolves that tree's files
with `fabrics_sim.utils.robot_trees.robot_tree_root(tree)`, which downloads the
pinned folder through the Hugging Face cache (`$HF_HOME`, default
`~/.cache/huggingface`). The cache is shared by every process, and the public
dataset needs no token or access request.

A cached file is trusted as written and never re-hashed. To check a cached
snapshot against the Hub:

```bash
hf cache verify nvidia/dex-assets --repo-type dataset --revision <commit>
```

Revisions share blobs. To repair a file it reports, remove its entry under
`snapshots/<commit>/` (`rm` removes a link, not the blob it points to; a forced
download keeps an entry that is a plain file), download it again at the pinned
commit and verify again:

```bash
hf download nvidia/dex-assets <file> --repo-type dataset --revision <commit> --force-download
```

## Working copies for asset regeneration

The [palm-frame](palm-control-frames.md), [collision-sphere](collision-spheres.md)
and [USD](robot-assets.md) generators write a separate copy, never the Hugging
Face cache. Download the pinned folders from `robot_trees.yaml` into a working
directory, for example:

```bash
hf download nvidia/dex-assets --repo-type dataset --revision <commit> --include 'robots/franka/*' --local-dir /tmp/dex-assets
```

Copy each tree's contents into one models directory and point `MODELS_DIR` at
it:

```bash
export MODELS_DIR=/absolute/path/to/models-copy
```

Keep the tree-relative `urdf/`, `USD/` and `collision_spheres/` layout. The
all-robot pipeline needs the contents of all four robot trees in that directory.
Generator entry points require `--models-dir "$MODELS_DIR"`; individual file
tools take explicit paths inside that copy.

## Publishing a changed tree

Inspect and validate the regenerated assets first: open every regenerated USD in
Isaac Sim, as described in [Robot USD assets](robot-assets.md#inspect-before-publishing).
Stage each changed robot separately with its root licence records, then upload
its folder with the Hugging Face tools:

```bash
hf upload nvidia/dex-assets /path/to/franka robots/franka --repo-type dataset \
    --delete 'urdf/franka/meshes/old_link.stl' --commit-message "franka: <what changed>"
```

`--delete` names, relative to the folder, each file the new upload no longer
holds. The command prints the commit URL; copy its full 40-hex commit into the
tree's pin in `robot_trees.yaml`.

Never rewrite a dataset's history (no force-push, squash or history-rewriting
deletion): every pin in every older commit of this repository and its consumers
names a commit that must stay fetchable.

## Licences

The trees are fetched separately from the software and keep their own terms.
[`THIRD_PARTY.md`](../../THIRD_PARTY.md) explains which licence, attribution and
notice files accompany each pinned tree, and
[`licenses/assets/PROVENANCE.json`](../../licenses/assets/PROVENANCE.json) maps
the retained copies to their pinned sources.
