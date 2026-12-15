# Flexiv Rizon 4s + Sharpa Wave hand: sources and modifications

This robot tree combines a Flexiv Rizon 4s arm and a Sharpa Wave right hand, joined by a
printed NVIDIA adapter and a retained wrist optical sensor frame. `LICENSE` holds both
upstream licences, each section reproduced verbatim under a header naming its pinned
source; the Sharpa `NOTICE` travels in `NOTICE` (flexiv_rdk ships no NOTICE file at the
pinned revision). Line endings of the Sharpa texts were normalized from CRLF to LF. The
Flexiv section ends with flexiv_rdk's appendix listing the C++ libraries its SDK depends
on; it is part of the upstream file and none of those libraries is shipped in this tree.

Paths below are relative to `urdf/rizon4s_sharpa/` in this tree, except `USD/` and
`collision_spheres/` paths, which are relative to the tree root. The published
`robots/rizon4s_sharpa` asset tree also carries `USD/rizon4s_sharpa/` and
`collision_spheres/rizon4s_sharpa.usda`,
which derive from the files below. In this tree and in those derived assets:

- Covered by the upstream licences: the material from the files listed under "Files
  covered", including the artist meshes treated as modified versions of them under
  "Modifications by NVIDIA".
- NVIDIA-authored work: the assets listed under "NVIDIA-authored assets", governed by
  the repository licence. The artist-layer row distinguishes NVIDIA's work from
  the Flexiv/Sharpa geometry.

## Upstream sources

| Part | Source | Upstream revision | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| Flexiv Rizon 4s URDF and meshes | <https://github.com/flexivrobotics/flexiv_rdk>, `resources/flexiv_Rizon4s_kinematics.urdf` and `resources/meshes/Rizon4s/` | tag `v1.8`, commit `a2dcedc637dc413b0e51c1b6442a614874d60f33` (identical in `v1.7`) | Flexiv Robotics | Apache-2.0 |
| Sharpa Wave right hand URDF and meshes | <https://github.com/sharpa-robotics/sharpa-urdf-usd-xml>, `wave_01/right_sharpa_wave/` | commit `6eea427eb24189519f32b9f21674cd534d3f973c` | Sharpa Group (Copyright 2025) | Apache-2.0 |
| Earlier Sharpa Wave sensor USD | same repository, `wave1.3/right_sharpa_wave/right_sharpa_wave/` | tag `v4.0.0`, commit `86c51ae27185bafc5c45c7aaa93f7b5a96e035c6` | Sharpa Group | Apache-2.0 |

Files covered (byte-identical to the named revision unless a change is listed below):

- Flexiv: `rizon4s_kinematics.urdf`, `meshes/collision/link*.stl`, `meshes/visual/link*.{obj,mtl}`,
  `meshes/visual/ring.{obj,mtl}`.
- Sharpa (`6eea427`): `right_sharpa_wave.urdf`, `right_sharpa_wave/meshes/*.STL`.
- Sharpa (`v4.0.0`): `right_sharpa_wave/configuration/right_sharpa_wave_sensor.usd`.

The sensor USD is retained unmodified. The unused vendor entrypoint
`right_sharpa_wave/right_sharpa_wave.usd` and its base, physics and robot configuration
layers have been removed together; the generated robot USDs use a separate hierarchy.

## NVIDIA-authored assets

NVIDIA-authored work is governed by the fabrics-sim repository licence
(the root `LICENSE`; in a published tree, the last section of `LICENSE`).
The vendor geometry identified below retains its upstream terms; NVIDIA's authorship of
a tessellation or an appearance layer does not relicense the source model.

| Part | Source | fabrics-sim commit | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| Galbot adapter and camera mount | NVIDIA adapter CAD tessellated by `scripts/build_rizon4s_wrist_meshes.py`; `meshes/galbot_adapter_camera_mount_*.stl` | `323b33867bd8ef004d38eb8a28548423c0c43de7` | NVIDIA CORPORATION & AFFILIATES | Repository LICENSE |
| Artist layer | NVIDIA internal artist models; `rizon4s_sharpa_no_spheres/rizon4s_sharpa_artist_layer.usda` | Artist imports `00f121037b640cd973760db41c71bd9ba68c7e61`, `bd87e131b605355b2635002eb41ef3c494cb2872`; donor layer extracted in `2ede0d9def20965be736863884c1f9e1853d8fb0` | NVIDIA CORPORATION & AFFILIATES (artist work); Flexiv Robotics and Sharpa Group (geometry identified below) | Repository LICENSE for NVIDIA's work; Apache-2.0 for the modified upstream meshes described below |
| Artist textures | NVIDIA photographs of the robot; `t_Rizon4s_*.100N.png` and `t_Sharpa_*.png` in `rizon4s_sharpa_no_spheres/textures/` and `USD/rizon4s_sharpa/textures/` | Artist imports `00f121037b640cd973760db41c71bd9ba68c7e61`, `bd87e131b605355b2635002eb41ef3c494cb2872` | NVIDIA CORPORATION & AFFILIATES | Repository LICENSE |

## Modifications by NVIDIA

- **Rizon URDF.** `rizon4s_kinematics.urdf` rewrites the `package://meshes/Rizon4s/…` mesh
  paths to paths relative to `urdf/rizon4s_sharpa/`, sets the upstream's zero `izz` of `link2`–`link6`
  to 0.005, the zero inertia of `link7` to 0.003 and the `flange` link's zero mass and
  inertia to 0.01 kg and 1e-5; all other masses and inertias are Flexiv's. The file carries
  this change notice in a comment. The geometry of the Rizon meshes listed under "Files
  covered" is not changed.
- **Sharpa URDF.** `right_sharpa_wave.urdf` is the vendor's
  `right_sharpa_wave_with_flange.urdf` with the `right_hand_flange` root link and its fixed
  joint removed, so `right_hand_wrist` is the root and seats directly in the adapter. The
  file carries this change notice in a comment.
- **Artist appearance.** An NVIDIA artist produced the artist layer
  `rizon4s_sharpa_no_spheres/rizon4s_sharpa_artist_layer.usda` and its textures internally
  at NVIDIA (owner's statement via the project lead, 2026-11-24). That authorship does not by
  itself settle the licence of the layer's meshes, which the Meshes item below sets out.
  - Meshes: the UV-mapped Rizon arm `shell` meshes of `base_link` and `link1`–`link7` and the
    Sharpa hand meshes of the finger `MCP_VL`, `PP` and `MP` links and the thumb `CMC_VL`,
    `MC`, `MCP_VL` and `PP` links lie, in the same link frames, within a median
    closest-point distance of 0.12–0.64 mm of the covered Flexiv and Sharpa mesh of their
    link (measured 2026-11-24 from up to 3000 sampled vertices per mesh). On that basis
    they are treated as modified versions of those files under their licences in `LICENSE`,
    and this entry is their change notice.
  - Unused donor meshes: the layer also contains NVIDIA-authored
    `right_hand_C_MC`, `right_pinky_MC`, fingertip `DP` and elastomer artist meshes of an
    earlier hand revision; none of these is embedded in the shipped USDs.
  - Textures: the Rizon UDIM sets (`t_Rizon4s_*.100N.png`) and the Sharpa hand textures
    (`t_Sharpa_*.png`) in `rizon4s_sharpa_no_spheres/textures/` and
    `USD/rizon4s_sharpa/textures/` were made from NVIDIA's own photographs of the robot
    (same statement) and are governed by the repository licence.
  - Use: of the layer's meshes, the shipped USDs (`rizon4s_sharpa_no_spheres/*_generated.usd`
    and `USD/rizon4s_sharpa/rizon4s_sharpa.usd`) contain the Flexiv/Sharpa derivative
    meshes named under Meshes, so this change notice extends to them, and they reference these textures;
    `scripts/generate_rizon4s_sharpa_usd.py` builds them.
- **Adapter (NVIDIA-authored).** `meshes/galbot_adapter_camera_mount_*.stl` are tessellated
  from NVIDIA's adapter CAD by `scripts/build_rizon4s_wrist_meshes.py`; the adapter inertial in
  `rizon4s_wrist_assembly.urdf` is the CAD solid's volume at PLA density. The retained
  optical sensor frame keeps its existing 25 g mass, centre of mass and inertia
  numbers unchanged; no new physical camera model or inertia is inferred.
- **Combined robot.** `rizon4s_sharpa_{no_spheres,spheres}.urdf` are generated by xacro
  from the `.urdf.xacro` files of `urdf/rizon4s_sharpa/`, which include the arm, the hand, the
  adapter assembly and palm control-point frames (`rizon4s_palm_points.urdf`, generated by
  `scripts/generate_palm_control_frames.py`). Link and joint names of the upstream parts
  are kept.
- **Collision spheres.** `rizon4s_collision_spheres.urdf` (generated by
  `scripts/generate_collision_spheres.py` from `sphere_gen_config.yaml`) adds fixed sphere
  links for fabric collision avoidance; `rizon4s_sharpa_spheres.urdf` includes them and
  `collision_spheres/rizon4s_sharpa.usda` carries the ordered set the fabric reads.
- **URDF→USD conversion.** `rizon4s_sharpa_no_spheres/*_generated.usd` and
  `USD/rizon4s_sharpa/rizon4s_sharpa.usd` are generated from
  `rizon4s_sharpa_no_spheres.urdf` by NVIDIA's ingestion scripts
  (`scripts/generate_rizon4s_sharpa_usd.py`, `scripts/urdf_to_usd.py`, Isaac URDF importer),
  with the artist appearance layer grafted on and `baseFixture={floating,fixed}` variants
  added; `rizon4s_kinematics/` is a conversion of the arm alone that arrived with the
  first import.
- **USD delta layers.** Fabric frames and home pose (`rizon4s_sharpa_fabrics_delta.usda`),
  PhysX drive gains, force limits, initial joint state and solver settings
  (`rizon4s_sharpa_physics_delta.usda`) and the RL reset pose (`rizon4s_sharpa_rl_delta.usda`)
  are authored over the converted base in `USD/rizon4s_sharpa/`; the composed
  profiles are `rizon4s_sharpa_*.usd` there, and its `CHANGELOG.md` records every layer.

## CAD mesh exclusion and retained controller collision model (2026-12-03)

The three Basler-derived wrist-camera housing STL files and their embedded USD
visual and physical-collision Mesh geometry are excluded from this export. Their
dedicated appearance materials are also excluded. No source-CAD mesh vertices,
faces or CAD generation input for that housing are shipped.

The original analytic fabric collision surrogate is retained unchanged: frame
`wrist_camera_optical_frame_sphere1`, radius 0.0172 m, at local offset
(-0.0000, -0.0000, 0.0120) m below `wrist_camera_optical_frame`. Its original name,
fixed frame, ordering and numerical values preserve the 64-sphere controller
collision interface and the 116-link combined sphere URDF. NVIDIA's sphere-fitting
code originally generated this approximation from the former housing mesh; it is
not described here as an independently designed camera model.

The camera mesh-fitting group remains excluded from `sphere_gen_config.yaml`:
it must not refer to or require the removed housing STL. The retained analytic
sphere is authored controller data in the checked sphere URDF/USD records.
The current mesh-fitting generator overwrites the complete sphere output from
its configured groups, so a future full regeneration must explicitly preserve
this authored numeric record; generating only the remaining mesh groups would
drop it and change the controller interface.

The optical rigid body, fixed joint and measured camera calibration interface
are retained. Existing transforms, mass, centre of mass and inertia numbers are
unchanged; no replacement inertia is inferred. The CAD mesh removal changes
rendered and physical mesh-collision geometry, while retaining the original
analytic controller collision model. This record makes no claim of hardware,
simulator, policy-performance or physical-equivalence validation. Unrelated arm,
hand, NVIDIA adapter, artist geometry and photographs keep their recorded sources
and terms above. LICENSE and NOTICE are unchanged.
