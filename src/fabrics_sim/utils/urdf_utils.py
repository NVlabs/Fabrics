"""URDF tree utility functions for kinematic tree traversal and link analysis."""

import xml.etree.ElementTree as ET


def build_children_map_from_urdf(urdf_path):
    """Parse URDF and build parent->children and child->parent link mappings.

    :param urdf_path: path to URDF file
    :return: (children_map, parent_map) where
        children_map[parent_link] = [child_link, ...]
        parent_map[child_link] = parent_link
    Also builds joint_type_map[child_link] = joint_type_str for hop distance.
    """
    children_map = {}
    parent_map = {}
    joint_type_map = {}
    tree = ET.parse(urdf_path)
    for joint_elem in tree.findall('.//joint'):
        p_elem = joint_elem.find('parent')
        c_elem = joint_elem.find('child')
        if p_elem is None or c_elem is None:
            continue
        parent = p_elem.get('link')
        child = c_elem.get('link')
        jtype = joint_elem.get('type', 'fixed')
        children_map.setdefault(parent, []).append(child)
        parent_map[child] = parent
        joint_type_map[child] = jtype
    return children_map, parent_map, joint_type_map


def build_children_map_from_joints(joints):
    """Build parent->children and child->parent mappings from a list of joint
    objects (urdfpy or similar with .parent and .child attributes).

    :param joints: iterable of joint objects with .parent and .child str attrs
    :return: (children_map, parent_map, joint_type_map)
    """
    children_map = {}
    parent_map = {}
    joint_type_map = {}
    for joint in joints:
        children_map.setdefault(joint.parent, []).append(joint.child)
        parent_map[joint.child] = joint.parent
        joint_type_map[joint.child] = getattr(joint, 'joint_type', 'fixed')
    return children_map, parent_map, joint_type_map


def compute_link_hop_distance(link_a, link_b, children_map, parent_map,
                              joint_type_map=None):
    """Compute the number of actuated joint hops between two links via BFS.

    Fixed joints count as 0 hops (links connected by fixed joints are treated
    as the same rigid body). Revolute/prismatic/continuous joints count as 1 hop.

    :param joint_type_map: dict mapping child_link -> joint_type_str.
        If None, all joints count as 1 hop (legacy behavior).
    :return: int hop count, or float('inf') if no path exists
    """
    if link_a == link_b:
        return 0
    visited = {link_a: 0}
    queue = [link_a]
    while queue:
        current = queue.pop(0)
        dist = visited[current]
        neighbors = list(children_map.get(current, []))
        if current in parent_map:
            neighbors.append(parent_map[current])
        for nb in neighbors:
            if nb not in visited:
                # Fixed joints cost 0 hops; actuated joints cost 1 hop
                if joint_type_map is not None:
                    # Determine which link is the child in this edge
                    if nb in joint_type_map and parent_map.get(nb) == current:
                        jtype = joint_type_map[nb]
                    elif current in joint_type_map and parent_map.get(current) == nb:
                        jtype = joint_type_map[current]
                    else:
                        jtype = 'fixed'
                    cost = 0 if jtype == 'fixed' else 1
                else:
                    cost = 1
                new_dist = dist + cost
                if nb not in visited or new_dist < visited[nb]:
                    visited[nb] = new_dist
                    if nb == link_b:
                        return new_dist
                    queue.append(nb)
    return float('inf')


def get_parent_link_for_sphere(sphere_frame, known_links):
    """Determine the parent link for a sphere frame name.

    Sphere frames follow the convention '{link_name}_sphere{N}'.
    If sphere_frame matches a known link exactly, returns that link.

    :param sphere_frame: e.g. 'link1_sphere2' or 'right_thumb_MC'
    :param known_links: iterable of known link names to match against
    :return: parent link name, or None if no match
    """
    for link_name in known_links:
        if (sphere_frame == link_name or
                sphere_frame.startswith(link_name + '_sphere')):
            return link_name
    return None


def build_link_to_body_part(body_parts, children_map, link_to_cspace_index=None):
    """Map each link to its owning body part by walking the kinematic tree.

    Each body part declares a root_frame. A link belongs to a body part if it
    is reachable from that root frame without crossing into another body part's
    root frame.

    :param body_parts: list of body part dicts with 'name', 'root_frame',
        'joint_indices' keys
    :param children_map: parent -> [child] mapping
    :param link_to_cspace_index: optional {link_name: cspace_idx} for fallback
    :return: dict {link_name: body_part_name}
    """
    link_to_bp = {}
    root_frames = set()
    for bp in body_parts:
        if 'root_frame' in bp:
            root_frames.add(bp['root_frame'])

    for bp in body_parts:
        if 'root_frame' not in bp:
            continue
        root = bp['root_frame']
        queue = [root]
        while queue:
            link = queue.pop(0)
            if link in link_to_bp:
                continue
            if link != root and link in root_frames:
                continue
            link_to_bp[link] = bp['name']
            for child in children_map.get(link, []):
                queue.append(child)

    # Fallback: assign remaining links via cspace index
    if link_to_cspace_index is not None:
        cspace_to_bp = {}
        for bp in body_parts:
            for idx in bp['joint_indices']:
                cspace_to_bp[idx] = bp['name']
        for link_name, cspace_idx in link_to_cspace_index.items():
            if link_name not in link_to_bp and cspace_idx in cspace_to_bp:
                link_to_bp[link_name] = cspace_to_bp[cspace_idx]

    return link_to_bp
