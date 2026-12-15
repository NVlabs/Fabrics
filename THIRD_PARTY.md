# Included code and separately fetched assets

`src/fabrics_sim/prod/import_urdf.py` derives from the historical NVIDIA Warp
importer. `NOTICE` identifies the source and FABRICS modifications;
`licenses/warp/LICENSE.md` retains that version's NVIDIA Source Code License for
Warp. This copied source has different terms from the separately installed
modern Warp package. NVIDIA's FABRICS modifications use the root `LICENSE`.

The robot and primitive-object trees selected in
`src/fabrics_sim/models/robot_trees.yaml` are fetched separately, rather than
bundled with the software source or wheel.
`licenses/assets/PROVENANCE.json` records their exact roots: dataset, commit and
folder. The applicable attribution, copyright, modification and license files
must accompany each corresponding asset payload; the root software license does
not replace those terms.

Exact copies of the five selected exports' attribution, license and notice files
are retained in `licenses/assets/`; `PROVENANCE.json` maps each copy to its pinned
source and hash. The Allegro source attribution remains indirect through cuRobo.
Robotiq-derived meshes retain BSD-3-Clause, including the PickNik copyright,
conditions and disclaimer reproduced in their asset license. The Rizon-Sharpa
v4 export excludes Basler dart housing STLs and embedded visual and physical
collision meshes. It retains the original 64-sphere controller model, including
the numeric camera surrogate fitted from the former housing mesh, and the
optical body, fixed joint and calibration.
DROID's Panda geometry and FR3 modifications have distinct recorded origins.
