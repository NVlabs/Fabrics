<div id="palm-control-frames"></div>

# Palm control frames

The fabric's palm pose attractor needs a set of control points on the hand to
define position and orientation targets. To keep targets consistent across
robots, every hand uses one canonical palm frame:

- **X axis**: toward the knuckles (finger direction)
- **Z axis**: out of the palm (normal to the palm surface)
- **Y axis**: Z × X (completes a right-handed frame)

[`scripts/generate_palm_control_frames.py`](../../scripts/generate_palm_control_frames.py)
computes this frame from two knuckle positions and writes the URDF links and
joints needed for pose control: an `r_palm_ctrl` (or `l_palm_ctrl`) frame
parented to the palm link, plus six directional control points at ±0.25 m along
each canonical axis. Keep the default `--offset 0.25` for assets used with
`GlobalFabric`: its `convert_transform_to_points` method constructs targets at
±0.25 m, so a different offset would make the asset's control points inconsistent
with those targets.

Run it on a [working copy](asset-trees.md#working-copies-for-asset-regeneration)
of the robot's tree, never on the Hugging Face cache.

## Generate frames for a new robot

The script needs, for each hand:

- the palm link name;
- the index finger knuckle link name;
- another primary knuckle link name, for example the middle finger's;
- whether it is a right or left hand.

The format is `--hands SIDE:PALM_LINK:INDEX_KNUCKLE_LINK:PRIMARY_KNUCKLE_LINK`.

Patch an existing URDF in place, for a single hand:

```bash
python scripts/generate_palm_control_frames.py \
    --urdf_dir $MODELS_DIR/urdf/kuka_allegro \
    --urdf_name kuka_allegro \
    --hands right:palm_link:index_link_0:middle_link_0 \
    --mode patch
```

Write a separate file for xacro inclusion:

```bash
python scripts/generate_palm_control_frames.py \
    --urdf_dir $MODELS_DIR/urdf/rizon4s_sharpa \
    --urdf_name rizon4s_sharpa_spheres \
    --hands right:right_hand_C_MC:right_index_MCP_VL:right_middle_MCP_VL \
    --mode separate --output_file rizon4s_palm_points.urdf
```

A robot with two hands takes one `--hands` entry per hand (replace the
example link names with those in its URDF):

```bash
python scripts/generate_palm_control_frames.py \
    --urdf_dir /path/to/bimanual_robot \
    --urdf_name bimanual_robot \
    --hands right:r_palm:r_index:r_middle left:l_palm:l_index:l_middle \
    --mode patch
```

The script prints which URDF palm axes map to each canonical axis and the
computed rotation, so you can check that the result makes sense. Use
`--mode print` for a dry run.

After generating the frames, list them in the arm's `palm_control_point_frames`
in the robot configuration (for example `r_palm_ctrl`, `r_palm_ctrl_xp`, …,
`r_palm_ctrl_zn`; see [Robots and worlds](robots.md#what-a-configuration-declares)).
With `--mode separate`, compile the xacro again.

## How the canonical frame is computed

1. The index and primary knuckle positions are resolved in the palm link's frame,
   walking through intermediate joints if needed.
2. For a right hand, `Z = normalize(index_pos × primary_pos)`. For a left hand the
   order of the cross product is reversed, so Z still points out of the palm.
3. `X = normalize(mean(index_pos, primary_pos) − Z component)`: the average
   knuckle direction projected onto the palm plane.
4. `Y = Z × X`.
5. The resulting rotation is stored as a fixed joint in the URDF.
