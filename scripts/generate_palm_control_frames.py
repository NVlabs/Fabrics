#!/usr/bin/env python3
"""
Generate canonical palm control frames for a robot hand URDF.

Convention:
  - X axis: toward the knuckles (finger direction)
  - Z axis: out of the palm (normal to palm surface)
  - Y axis: Z x X (completes right-handed frame)

The canonical frame is computed from two knuckle positions relative to the
palm link. For a right hand, Z = normalize(index_knuckle x primary_knuckle).
For a left hand, the cross product order is reversed so Z still points outward.

The result is a fixed joint/link parented to the URDF palm link, with 6
directional control points at +/-0.25m along each axis.

Naming convention:
  r_palm_ctrl / l_palm_ctrl  (the canonical frame)
  r_palm_ctrl_xp, r_palm_ctrl_xn, ...  (directional points)

Usage:
  # Single right hand:
  python generate_palm_control_frames.py \\
      --urdf_dir $MODELS_DIR/urdf/kuka_allegro \\
      --urdf_name kuka_allegro \\
      --hands right:palm_link:index_link_0:middle_link_0 \\
      --mode patch

  # Single right hand (separate file for xacro inclusion):
  python generate_palm_control_frames.py \\
      --urdf_dir $MODELS_DIR/urdf/rizon4s_sharpa \\
      --urdf_name rizon4s_sharpa_spheres \\
      --hands right:right_hand_C_MC:right_index_MCP_VL:right_middle_MCP_VL \\
      --mode separate --output_file rizon4s_palm_points.urdf

  # Robot with two hands:
  python generate_palm_control_frames.py \\
      --urdf_dir /path/to/bimanual_robot \\
      --urdf_name bimanual_robot \\
      --hands right:r_palm:r_index_knuckle:r_middle_knuckle \\
             left:l_palm:l_index_knuckle:l_middle_knuckle \\
      --mode patch

Hand spec format: SIDE:PALM_LINK:INDEX_KNUCKLE_LINK:PRIMARY_KNUCKLE_LINK
  SIDE: "right" or "left"
  PALM_LINK: URDF link name of the palm
  INDEX_KNUCKLE_LINK: URDF link name of the index finger knuckle
  PRIMARY_KNUCKLE_LINK: URDF link name of another primary knuckle (e.g. middle)
"""

import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

CONTROL_POINT_OFFSET = 0.25  # meters


def parse_origin(joint_elem):
    """Extract xyz and rpy from a joint's <origin> element."""
    origin = joint_elem.find("origin")
    if origin is None:
        return np.zeros(3), np.zeros(3)
    xyz_str = origin.get("xyz", "0 0 0")
    rpy_str = origin.get("rpy", "0 0 0")
    xyz = np.array([float(x) for x in xyz_str.split()])
    rpy = np.array([float(x) for x in rpy_str.split()])
    return xyz, rpy


def rpy_to_matrix(rpy):
    """Convert roll-pitch-yaw (XYZ extrinsic) to 3x3 rotation matrix."""
    return Rotation.from_euler("xyz", rpy).as_matrix()


def matrix_to_rpy(R):
    """Convert 3x3 rotation matrix to roll-pitch-yaw."""
    return Rotation.from_matrix(R).as_euler("xyz")


def build_kinematic_tree(root):
    """Build parent->child link mapping and joint data from URDF XML."""
    joints = {}
    parent_to_children = {}
    link_to_parent_joint = {}

    for joint in root.iter("joint"):
        parent_elem = joint.find("parent")
        child_elem = joint.find("child")
        if parent_elem is None or child_elem is None:
            continue  # Skip transmission/gazebo joint refs
        jname = joint.get("name")
        parent_link = parent_elem.get("link")
        child_link = child_elem.get("link")
        xyz, rpy = parse_origin(joint)

        joints[jname] = {
            "name": jname,
            "type": joint.get("type", "fixed"),
            "parent": parent_link,
            "child": child_link,
            "xyz": xyz,
            "rpy": rpy,
        }

        if parent_link not in parent_to_children:
            parent_to_children[parent_link] = []
        parent_to_children[parent_link].append(jname)
        link_to_parent_joint[child_link] = jname

    return joints, parent_to_children, link_to_parent_joint


def get_link_position_in_ancestor(joints, parent_to_children,
                                  ancestor_link, target_link):
    """Get the position of target_link in ancestor_link's frame via BFS."""
    from collections import deque
    queue = deque([(ancestor_link, np.eye(3), np.zeros(3))])
    visited = {ancestor_link}

    while queue:
        current_link, R_accum, t_accum = queue.popleft()

        if current_link == target_link:
            return t_accum

        if current_link not in parent_to_children:
            continue

        for jname in parent_to_children[current_link]:
            j = joints[jname]
            clink = j["child"]
            if clink in visited:
                continue
            visited.add(clink)
            R_j = rpy_to_matrix(j["rpy"])
            t_j = j["xyz"]
            R_new = R_accum @ R_j
            t_new = R_accum @ t_j + t_accum
            queue.append((clink, R_new, t_new))

    raise ValueError(f"No path from {ancestor_link} to {target_link}")


def compute_canonical_frame(palm_link, index_pos, primary_pos, handedness):
    """Compute the canonical palm control frame rotation.

    Args:
        palm_link: name of the palm link (for diagnostics)
        index_pos: 3D position of index knuckle in palm frame
        primary_pos: 3D position of primary knuckle in palm frame
        handedness: 'right' or 'left'

    Returns:
        R_canonical: 3x3 rotation matrix from palm_link frame to canonical frame
    """
    # Cross product to get palm normal direction
    # Right hand: index x primary -> out of palm
    # Left hand: primary x index -> out of palm
    if handedness == "right":
        Z_raw = np.cross(index_pos, primary_pos)
    else:
        Z_raw = np.cross(primary_pos, index_pos)

    Z_norm = np.linalg.norm(Z_raw)
    if Z_norm < 1e-8:
        raise ValueError(
            "Cross product of knuckle vectors is near zero - knuckles may be "
            "collinear with palm origin. Check URDF geometry."
        )
    Z_candidate = Z_raw / Z_norm

    # X direction: average of the two knuckle vectors, projected onto palm plane
    X_raw = (index_pos + primary_pos) / 2.0
    X_raw = X_raw - np.dot(X_raw, Z_candidate) * Z_candidate
    X_norm = np.linalg.norm(X_raw)
    if X_norm < 1e-8:
        raise ValueError("X direction is degenerate after projection")
    X_candidate = X_raw / X_norm

    # Y = Z x X
    Y_candidate = np.cross(Z_candidate, X_candidate)

    # Diagnostics: which URDF palm axes best align with each canonical axis
    palm_axes = np.eye(3)
    for canon_name, canon_vec in [("X", X_candidate), ("Y", Y_candidate),
                                   ("Z", Z_candidate)]:
        dots = [np.dot(canon_vec, palm_axes[:, i]) for i in range(3)]
        best_idx = np.argmax(np.abs(dots))
        best_sign = "+" if dots[best_idx] > 0 else "-"
        best_axis = ["X", "Y", "Z"][best_idx]
        print(f"  Canonical {canon_name} -> palm {best_sign}{best_axis} "
              f"(dot={dots[best_idx]:.4f})")

    # Columns are canonical X, Y, Z expressed in palm frame
    R_canonical = np.column_stack([X_candidate, Y_candidate, Z_candidate])
    return R_canonical


def generate_control_frame_urdf(palm_link, R_canonical, handedness, offset=0.25):
    """Generate URDF XML elements for the canonical palm control frame."""
    prefix = "r" if handedness == "right" else "l"
    frame_name = f"{prefix}_palm_ctrl"

    rpy = matrix_to_rpy(R_canonical)
    rpy_str = f"{rpy[0]:.8f} {rpy[1]:.8f} {rpy[2]:.8f}"

    elements = []

    inertial_str = (
        '<inertial>'
        '<mass value="0.04"/>'
        '<inertia ixx="5.1458e-5" ixy="0" ixz="0" '
        'iyy="5.1458e-5" iyz="0" izz="6.125e-5"/>'
        '</inertial>'
    )

    # Main canonical frame link + joint
    link = ET.Element("link", name=frame_name)
    link.append(ET.fromstring(inertial_str))

    joint = ET.Element("joint", name=f"{frame_name}_joint", type="fixed")
    ET.SubElement(joint, "origin", rpy=rpy_str, xyz="0 0 0")
    ET.SubElement(joint, "parent", link=palm_link)
    ET.SubElement(joint, "child", link=frame_name)
    elements.append((link, joint))

    # 6 directional control points
    directions = [
        ("xp", f"{offset} 0 0"),
        ("xn", f"{-offset} 0 0"),
        ("yp", f"0 {offset} 0"),
        ("yn", f"0 {-offset} 0"),
        ("zp", f"0 0 {offset}"),
        ("zn", f"0 0 {-offset}"),
    ]

    for suffix, xyz_str in directions:
        pt_name = f"{frame_name}_{suffix}"

        pt_link = ET.Element("link", name=pt_name)
        pt_link.append(ET.fromstring(inertial_str))

        pt_joint = ET.Element("joint", name=f"{pt_name}_joint", type="fixed")
        ET.SubElement(pt_joint, "origin", rpy="0 0 0", xyz=xyz_str)
        ET.SubElement(pt_joint, "parent", link=frame_name)
        ET.SubElement(pt_joint, "child", link=pt_name)
        elements.append((pt_link, pt_joint))

    return frame_name, elements


def write_separate_urdf(all_elements, output_path,
                        robot_name="palm_control_frames"):
    """Write control frame elements as a standalone URDF (for xacro inclusion)."""
    root = ET.Element("robot", name=robot_name,
                       **{"xmlns:xacro": "http://www.ros.org/wiki/xacro"})

    root.append(ET.Comment(
        " Canonical palm control frames. "
        "Auto-generated by generate_palm_control_frames.py "
    ))

    for link_elem, joint_elem in all_elements:
        root.append(ET.Element("_blank"))  # spacer
        root.append(link_elem)
        root.append(joint_elem)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")

    raw = ET.tostring(root, encoding="unicode", xml_declaration=True)
    raw = raw.replace("<_blank />", "")
    raw = re.sub(r'\n\s*\n\s*\n', '\n\n', raw)

    with open(output_path, "w") as f:
        f.write(raw)
        f.write("\n")

    print(f"  Written to: {output_path}")


def patch_existing_urdf(urdf_path, all_elements, old_control_point_names):
    """Patch an existing URDF: remove old control points, add new ones."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    # Remove old control point links and joints
    to_remove = []
    for elem in root:
        if elem.tag == "link" and elem.get("name") in old_control_point_names:
            to_remove.append(elem)
        elif elem.tag == "joint":
            child = elem.find("child")
            if child is not None and child.get("link") in old_control_point_names:
                to_remove.append(elem)

    for elem in to_remove:
        root.remove(elem)
        print(f"  Removed: {elem.tag} '{elem.get('name')}'")

    # Add new elements
    for link_elem, joint_elem in all_elements:
        root.append(link_elem)
        root.append(joint_elem)
        print(f"  Added: link '{link_elem.get('name')}', "
              f"joint '{joint_elem.get('name')}'")

    ET.indent(tree, space="  ")
    tree.write(urdf_path, encoding="unicode", xml_declaration=True)

    with open(urdf_path, "a") as f:
        f.write("\n")

    print(f"  Patched: {urdf_path}")


def find_urdf_file(urdf_dir, urdf_name):
    """Find the URDF file, trying .urdf and .urdf.xacro extensions."""
    for ext in [".urdf", ".urdf.xacro"]:
        path = os.path.join(urdf_dir, urdf_name + ext)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"No URDF found for '{urdf_name}' in {urdf_dir}. "
        f"Tried .urdf and .urdf.xacro extensions."
    )


def parse_hand_spec(spec_str):
    """Parse a hand specification string.

    Format: SIDE:PALM_LINK:INDEX_KNUCKLE_LINK:PRIMARY_KNUCKLE_LINK
    """
    parts = spec_str.split(":")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"Hand spec must be SIDE:PALM_LINK:INDEX_LINK:PRIMARY_LINK, "
            f"got '{spec_str}'"
        )
    side, palm_link, index_link, primary_link = parts
    if side not in ("right", "left"):
        raise argparse.ArgumentTypeError(
            f"Side must be 'right' or 'left', got '{side}'"
        )
    return {
        "side": side,
        "palm_link": palm_link,
        "index_link": index_link,
        "primary_link": primary_link,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate canonical palm control frames for a robot hand URDF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--urdf_dir", required=True,
                        help="Path to robot model directory containing URDFs")
    parser.add_argument("--urdf_name", required=True,
                        help="URDF filename (without extension)")
    parser.add_argument("--hands", nargs="+", type=parse_hand_spec, required=True,
                        help="Hand specifications. Format: "
                             "SIDE:PALM_LINK:INDEX_LINK:PRIMARY_LINK "
                             "(e.g. right:palm_link:index_link_0:middle_link_0)")
    parser.add_argument("--mode", choices=["patch", "separate", "print"],
                        default="print",
                        help="Output mode: 'patch' modifies existing URDF, "
                             "'separate' writes a new URDF file, "
                             "'print' just prints diagnostics (default)")
    parser.add_argument("--output_file", default=None,
                        help="Output filename for 'separate' mode "
                             "(written in urdf_dir)")
    parser.add_argument("--offset", type=float, default=CONTROL_POINT_OFFSET,
                        help=f"Control point offset in meters "
                             f"(default: {CONTROL_POINT_OFFSET})")

    args = parser.parse_args()

    # Resolve paths
    urdf_dir = os.path.abspath(args.urdf_dir)
    urdf_path = find_urdf_file(urdf_dir, args.urdf_name)

    print(f"URDF: {urdf_path}")

    # Parse URDF
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    # Build kinematic tree once
    joints, parent_to_children, link_to_parent_joint = build_kinematic_tree(root)

    # Validate all specified links exist
    all_links = set()
    for link in root.iter("link"):
        name = link.get("name")
        if name:
            all_links.add(name)

    for hand in args.hands:
        for key in ["palm_link", "index_link", "primary_link"]:
            link_name = hand[key]
            if link_name not in all_links:
                print(f"ERROR: {key} '{link_name}' not found in URDF")
                print(f"  Available links containing similar text:")
                for l in sorted(all_links):
                    if any(part in l.lower() for part in link_name.lower().split("_")):
                        print(f"    {l}")
                sys.exit(1)

    # Process each hand
    all_elements = []
    all_frame_names = []

    for hand in args.hands:
        side = hand["side"]
        palm_link = hand["palm_link"]
        index_link = hand["index_link"]
        primary_link = hand["primary_link"]

        print(f"\n--- {side} hand ---")
        print(f"  Palm: {palm_link}")
        print(f"  Index knuckle: {index_link}")
        print(f"  Primary knuckle: {primary_link}")

        # Get knuckle positions in palm frame
        index_pos = get_link_position_in_ancestor(
            joints, parent_to_children, palm_link, index_link)
        primary_pos = get_link_position_in_ancestor(
            joints, parent_to_children, palm_link, primary_link)

        print(f"  Index position in palm frame: "
              f"[{index_pos[0]:.4f}, {index_pos[1]:.4f}, {index_pos[2]:.4f}]")
        print(f"  Primary position in palm frame: "
              f"[{primary_pos[0]:.4f}, {primary_pos[1]:.4f}, {primary_pos[2]:.4f}]")

        # Compute canonical frame
        print(f"\n  Computing canonical frame:")
        R_canonical = compute_canonical_frame(
            palm_link, index_pos, primary_pos, side)

        det = np.linalg.det(R_canonical)
        rpy = matrix_to_rpy(R_canonical)
        print(f"\n  Determinant: {det:.6f}")
        print(f"  RPY (rad): [{rpy[0]:.6f}, {rpy[1]:.6f}, {rpy[2]:.6f}]")
        print(f"  RPY (deg): [{np.degrees(rpy[0]):.2f}, "
              f"{np.degrees(rpy[1]):.2f}, {np.degrees(rpy[2]):.2f}]")

        # Generate URDF elements
        frame_name, elements = generate_control_frame_urdf(
            palm_link, R_canonical, side, args.offset)
        all_elements.extend(elements)
        all_frame_names.append(frame_name)

        print(f"\n  Generated: {frame_name}, "
              + ", ".join(f"{frame_name}_{s}"
                          for s in ["xp", "xn", "yp", "yn", "zp", "zn"]))

    # Collect old control point names to remove when patching
    old_names = set()
    for prefix in ["palm_x", "palm_x_neg", "palm_y", "palm_y_neg",
                    "palm_z", "palm_z_neg"]:
        old_names.add(prefix)
    # Also remove any previously generated canonical frames
    for link in root.iter("link"):
        name = link.get("name")
        if name and "_palm_ctrl" in name:
            old_names.add(name)

    # Output
    if args.mode == "print":
        print("\nDry run - no files modified. Use --mode patch|separate to apply.")
        print("\nGenerated URDF snippet:")
        for link_elem, joint_elem in all_elements:
            print(f"  {ET.tostring(link_elem, encoding='unicode')}")
            print(f"  {ET.tostring(joint_elem, encoding='unicode')}")

    elif args.mode == "patch":
        print(f"\nPatching URDF: {urdf_path}")
        patch_existing_urdf(urdf_path, all_elements, old_names)

    elif args.mode == "separate":
        if args.output_file is None:
            print("ERROR: --output_file required for 'separate' mode")
            sys.exit(1)
        output_path = os.path.join(urdf_dir, args.output_file)
        print(f"\nWriting separate URDF: {output_path}")
        write_separate_urdf(all_elements, output_path)

    # Print suggested YAML config for each hand
    for frame_name in all_frame_names:
        print(f"\nSuggested palm_control_point_frames YAML ({frame_name}):")
        print(f"      palm_control_point_frames:")
        print(f'        - "{frame_name}"')
        for suffix in ["xp", "xn", "yp", "yn", "zp", "zn"]:
            print(f'        - "{frame_name}_{suffix}"')


if __name__ == "__main__":
    main()
