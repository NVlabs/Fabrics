#!/usr/bin/env python3
"""
Generate collision spheres for a robot.

Two modes:

1. init -- Auto-discover links with collision meshes from a URDF and generate
   a sphere_gen_config.yaml with sensible defaults::

     python scripts/generate_collision_spheres.py init \\
         --models-dir "$MODELS_DIR" \\
         --urdf "$MODELS_DIR/urdf/robot/robot.urdf" \\
         --output_config path/to/sphere_gen_config.yaml

2. generate (default) -- Run CMA-ES sphere fitting from an existing config::

     python scripts/generate_collision_spheres.py generate config.yaml --models-dir "$MODELS_DIR"
     python scripts/generate_collision_spheres.py generate config.yaml --models-dir "$MODELS_DIR" --dry_run
     python scripts/generate_collision_spheres.py generate config.yaml --models-dir "$MODELS_DIR" --groups upper_arm wrist
"""

import argparse
import math
import os
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Sphere overlap / pruning
# ---------------------------------------------------------------------------

def sphere_overlap_fraction(c1, r1, c2, r2):
    """Estimate fraction of sphere 1's volume inside sphere 2."""
    d = np.linalg.norm(c1 - c2)
    if d + r1 <= r2:
        return 1.0
    if d >= r1 + r2:
        return 0.0
    part1 = (r1 + r2 - d)
    part2 = (d**2 + 2*d*(r1 + r2) - 3*(r1 - r2)**2)
    intersection_vol = max(math.pi / (12 * d) * part1**2 * part2, 0)
    vol1 = (4.0/3.0) * math.pi * r1**3
    if vol1 < 1e-15:
        return 0.0
    return min(intersection_vol / vol1, 1.0)


def prune_contained_spheres(spheres, overlap_threshold):
    """Remove spheres that are mostly contained inside a larger sibling."""
    if len(spheres) <= 1:
        return spheres
    indexed = sorted(enumerate(spheres), key=lambda x: -x[1][1])
    keep = set(range(len(spheres)))
    for i, (idx_i, (c_i, r_i)) in enumerate(indexed):
        if idx_i not in keep:
            continue
        for j in range(i + 1, len(indexed)):
            idx_j, (c_j, r_j) = indexed[j]
            if idx_j not in keep:
                continue
            if sphere_overlap_fraction(c_j, r_j, c_i, r_i) >= overlap_threshold:
                keep.discard(idx_j)
    return [spheres[i] for i in sorted(keep)]


# ---------------------------------------------------------------------------
# Run sphere_gen as subprocess (avoids memory accumulation)
# ---------------------------------------------------------------------------

SPHERE_RE = re.compile(
    r'sphere\d+:\s+center=\(([^)]+)\),\s+radius=([0-9.]+)')


def run_sphere_gen_subprocess(mesh_path, min_spheres, max_spheres, padding,
                              cmaes_defaults):
    """Run sphere_gen as a subprocess, parse output, return [(center, radius)]."""
    cmd = [
        sys.executable, '-m', 'fabrics_sim.utils.sphere_gen',
        mesh_path,
        '--min_spheres', str(min_spheres),
        '--max_spheres', str(max_spheres),
        '--padding', str(padding),
        '--pitch', str(cmaes_defaults.get('pitch', 0.002)),
        '--min_radius', str(cmaes_defaults.get('min_radius', 0.002)),
        '--max_generations', str(cmaes_defaults.get('max_generations', 300)),
        '--seed', str(cmaes_defaults.get('seed', 42)),
        '--convex_hull',
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        print("    ERROR running sphere_gen:")
        print("    %s" % result.stderr[-500:] if result.stderr else "    (no stderr)")
        return []

    spheres = []
    for match in SPHERE_RE.finditer(result.stdout):
        coords = [float(x) for x in match.group(1).split(',')]
        radius = float(match.group(2))
        spheres.append((np.array(coords), radius))

    return spheres


# ---------------------------------------------------------------------------
# URDF generation
# ---------------------------------------------------------------------------

def build_urdf_elements(
    link_name: str, spheres: list[tuple[NDArray[np.float64], float]], *, preserve_precision: bool = False,
) -> list[tuple[ET.Element, ET.Element, str, float]]:
    """Build sphere frames with centres in the parent link frame, in metres.

    Fitted geometry uses four decimals; authored geometry retains its float values.

    Args:
        link_name: Parent robot link.
        spheres: Pairs of centre arrays shaped (3,) and radii, in metres.
        preserve_precision: Retain authored values instead of rounding a fitted result.

    Returns:
        Link and joint elements, frame names and serialized radii in input order.
    """
    elements = []
    for (sphere_name, joint_name), (center, radius) in zip(
            sphere_names(link_name, len(spheres)), spheres, strict=True):
        if preserve_precision:
            xyz_str = " ".join(str(float(coordinate)) for coordinate in center)
        else:
            xyz_str = "%.4f %.4f %.4f" % (center[0], center[1], center[2])
            radius = float(f"{radius:.4f}")

        link_elem = ET.Element("link", name=sphere_name)
        joint_elem = ET.Element("joint", name=joint_name, type="fixed")
        ET.SubElement(joint_elem, "parent", link=link_name)
        ET.SubElement(joint_elem, "child", link=sphere_name)
        ET.SubElement(joint_elem, "origin", rpy="0 0 0", xyz=xyz_str)
        ET.SubElement(joint_elem, "axis", xyz="0 0 1")
        elements.append((link_elem, joint_elem, sphere_name, radius))

    return elements


# Most spheres a group's fit produces per link when its config sets no max_spheres.
MAX_SPHERES = 3


def sphere_names(link_name: str, count: int) -> list[tuple[str, str]]:
    """Return the (sphere link, joint) names of a link's first ``count`` spheres."""
    return [("%s_sphere%d" % (link_name, i), "%s_joint_sphere%d" % (link_name, i))
            for i in range(1, count + 1)]


def write_urdf(all_elements, group_comments, output_path):
    """Write all sphere elements to a URDF file."""
    root = ET.Element("robot", name="collision_spheres",
                       **{"xmlns:xacro": "http://www.ros.org/wiki/xacro"})
    root.append(ET.Comment(
        " Collision spheres. Auto-generated by generate_collision_spheres.py "))
    for group_name, elements in all_elements:
        root.append(ET.Comment(" %s " % group_comments.get(group_name, group_name)))
        for link_elem, joint_elem, _, _ in elements:
            root.append(link_elem)
            root.append(joint_elem)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(output_path, encoding="unicode", xml_declaration=True)
    with open(output_path, "a") as f:
        f.write("\n")
    print("\nWritten URDF: %s" % output_path)


def collect_frames_and_radii(all_elements):
    """Collect all sphere frame names and radii from elements."""
    all_frames = []
    all_radii = []
    for _, elements in all_elements:
        for _, _, name, radius in elements:
            all_frames.append(name)
            all_radii.append(radius)
    return all_frames, all_radii


def print_yaml_config(all_frames: list[str], all_radii: list[float]) -> None:
    """Print the YAML collision_sphere_frames and collision_sphere_radii."""
    print("\n# Total: %d collision spheres" % len(all_frames))
    print("collision_sphere_frames:")
    quoted = ['"%s"' % f for f in all_frames]
    print("    [%s]" % ", ".join(quoted))
    print("collision_sphere_radii:")
    print("    " + yaml.safe_dump(all_radii, default_flow_style=True, width=math.inf).strip())


def run_xacro(xacro_configs, config_dir):
    """Run xacro compilation commands."""
    for xacro_cfg in xacro_configs:
        input_path = os.path.join(config_dir, xacro_cfg['input'])
        output_path = os.path.join(config_dir, xacro_cfg['output'])
        cmd = ['xacro', input_path, '-o', output_path]
        print("  xacro %s -> %s" % (xacro_cfg['input'], xacro_cfg['output']))
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=config_dir)
        if result.returncode != 0:
            print("    ERROR: %s" % result.stderr)
            return False
    return True


def resolve_mesh_path(mesh_file, mesh_dir, config_dir):
    """Resolve mesh path, trying mesh_dir then config_dir."""
    for base in [mesh_dir, config_dir]:
        path = os.path.join(base, mesh_file)
        if os.path.exists(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Init: auto-discover links and generate config
# ---------------------------------------------------------------------------

# Classification patterns and defaults based on Rizon4s Sharpa tuning
LINK_CLASSIFIERS = [
    # (group_name, link_name_pattern, defaults)
    # Order matters: first match wins.
    # padding_fraction: padding = fraction * bounding_box_diagonal (auto-scales to link size)
    ("base",        re.compile(r"^base_link$|^.*_link_0$", re.I),
     {"min_spheres": 1, "max_spheres": 1, "padding_fraction": 0.10}),
    ("arm",         re.compile(r"^link[0-9]+$|^.*_link_[0-9]+$", re.I),
     {"min_spheres": 2, "max_spheres": 2, "padding_fraction": 0.17}),
    ("palm",        re.compile(r"palm|hand.*MC$|hand.*base", re.I),
     {"min_spheres": 1, "max_spheres": 1, "padding_fraction": 0.30}),
    ("finger_mcp",  re.compile(r"MCP", re.I),
     {"min_spheres": 1, "max_spheres": 1, "padding_fraction": 0.12}),
    ("finger_mc",   re.compile(r"(thumb|pinky|little).*MC(?!P)", re.I),
     {"min_spheres": 2, "max_spheres": 5, "padding_fraction": 0.04}),
    ("finger_pp",   re.compile(r"_PP$|proximal", re.I),
     {"min_spheres": 1, "max_spheres": 3, "padding_fraction": 0.08}),
    ("finger_mp",   re.compile(r"_MP$|medial", re.I),
     {"min_spheres": 1, "max_spheres": 2, "padding_fraction": 0.09}),
    ("finger_dp",   re.compile(r"_DP$|distal", re.I),
     {"min_spheres": 1, "max_spheres": 2, "padding_fraction": 0.09}),
    ("fingertip",   re.compile(r"elastomer|fingertip|tip$|biotac", re.I),
     {"min_spheres": 1, "max_spheres": 1, "padding_fraction": 0.12}),
    ("bracket",     re.compile(r"bracket|mount|flange|coupler", re.I),
     {"min_spheres": 1, "max_spheres": 1, "padding_fraction": 0.10}),
    ("head",        re.compile(r"head|neck|camera", re.I),
     {"min_spheres": 1, "max_spheres": 2, "padding_fraction": 0.15}),
    ("torso",       re.compile(r"torso|chest|trunk|body", re.I),
     {"min_spheres": 2, "max_spheres": 4, "padding_fraction": 0.15}),
    ("leg",         re.compile(r"leg|thigh|shank|shin|knee|hip|ankle", re.I),
     {"min_spheres": 2, "max_spheres": 2, "padding_fraction": 0.17}),
    ("foot",        re.compile(r"foot|toe|sole", re.I),
     {"min_spheres": 1, "max_spheres": 2, "padding_fraction": 0.15}),
]


def discover_links_with_collision_meshes(urdf_path):
    """Parse URDF and return list of (link_name, mesh_filename) for all links
    that have a collision mesh, excluding existing sphere links."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    links = []
    for link in root.iter("link"):
        name = link.get("name")
        if not name or "sphere" in name:
            continue
        col = link.find("collision")
        if col is None:
            continue
        mesh = col.find(".//mesh")
        if mesh is None:
            continue
        filename = mesh.get("filename")
        if filename:
            links.append((name, filename))
    return links


def classify_link(link_name):
    """Classify a link into a group based on name patterns."""
    for group_name, pattern, defaults in LINK_CLASSIFIERS:
        if pattern.search(link_name):
            return group_name, defaults
    return "other", {"min_spheres": 1, "max_spheres": 2, "padding": 0.01}


def compute_bbox_diagonal(mesh_path):
    """Compute bounding box diagonal of a mesh file."""
    import trimesh
    mesh = trimesh.load(mesh_path)
    bb = mesh.bounding_box.extents
    return math.sqrt(bb[0]**2 + bb[1]**2 + bb[2]**2)


def generate_init_config(urdf_path: str, output_config_path: str, models_dir: Path) -> None:
    """Generate a sphere config whose asset paths are relative to the writable tree.

    Args:
        urdf_path: Source URDF inside models_dir.
        output_config_path: Destination for the generated YAML.
        models_dir: Writable model-tree root used by the generate subcommand.

    Raises:
        ValueError: If the source URDF is outside models_dir.
    """
    models_dir = models_dir.resolve()
    urdf_dir_path = Path(urdf_path).resolve().parent
    if not urdf_dir_path.is_relative_to(models_dir):
        raise ValueError(f"URDF must be inside --models-dir {models_dir}: {urdf_path}")
    relative_urdf_dir = urdf_dir_path.relative_to(models_dir)
    links = discover_links_with_collision_meshes(urdf_path)
    if not links:
        print("ERROR: no links with collision meshes found in %s" % urdf_path)
        sys.exit(1)

    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
    print("Discovered %d links with collision meshes:" % len(links))

    # Group links by classification
    groups = {}  # group_name -> {defaults, links: [(name, mesh, bbox_diag)]}
    for link_name, mesh_file in links:
        group_name, defaults = classify_link(link_name)
        if group_name not in groups:
            groups[group_name] = {"defaults": defaults, "links": []}

        # Compute bbox diagonal for padding calculation
        mesh_path = os.path.join(urdf_dir, mesh_file)
        if os.path.exists(mesh_path):
            bbox_diag = compute_bbox_diagonal(mesh_path)
        else:
            bbox_diag = 0.1  # fallback
        groups[group_name]["links"].append((link_name, mesh_file, bbox_diag))

        pad_frac = defaults.get("padding_fraction", 0.1)
        pad = pad_frac * bbox_diag
        print("  %-35s -> %-12s  bbox_diag=%.4f  padding=%.4f" %
              (link_name, group_name, bbox_diag, pad))

    # Build config
    config = {
        "source_urdf": str(Path(urdf_path).resolve().relative_to(models_dir)),
        "mesh_dir": str(relative_urdf_dir),
        "output_urdf": str(relative_urdf_dir / "collision_spheres.urdf"),
        "prune_overlap_ratio": 0.85,
        "cmaes_defaults": {
            "pitch": 0.002,
            "min_radius": 0.002,
            "max_generations": 400,
            "seed": 42,
        },
        "groups": [],
    }

    # Sort groups in a sensible order
    group_order = [g[0] for g in LINK_CLASSIFIERS] + ["other"]
    for group_name in group_order:
        if group_name not in groups:
            continue
        g = groups[group_name]
        pad_frac = g["defaults"].get("padding_fraction", 0.1)

        # Build per-link entries with resolved padding
        link_entries = []
        for ln, mf, bbox_diag in g["links"]:
            entry = {"name": ln, "mesh": mf}
            entry["padding"] = round(pad_frac * bbox_diag, 4)
            link_entries.append(entry)

        group_cfg = {
            "name": group_name,
            "links": link_entries,
            "min_spheres": g["defaults"]["min_spheres"],
            "max_spheres": g["defaults"]["max_spheres"],
            "padding_fraction": pad_frac,
        }
        config["groups"].append(group_cfg)

    # Write config
    output_path = os.path.abspath(output_config_path)

    # Use a custom dumper to get nice formatting
    class IndentDumper(yaml.Dumper):
        def increase_indent(self, flow=False, indentless=False):
            return super().increase_indent(flow, False)

    with open(output_path, "w") as f:
        f.write("# Collision sphere generation config\n")
        f.write("# Auto-generated from: %s\n" % os.path.basename(urdf_path))
        f.write("# Review and adjust padding/sphere counts per group before running.\n\n")
        yaml.dump(config, f, Dumper=IndentDumper, default_flow_style=False,
                  sort_keys=False)

    print("\nConfig written to: %s" % output_path)
    print("\nNext steps:")
    print("  1. Review the config and adjust padding/sphere counts per group")
    print("  2. Add xacro and collision_spheres_usd paths if needed")
    command = shlex.join([
        "python", "scripts/generate_collision_spheres.py", "generate",
        output_config_path, "--models-dir", str(models_dir),
    ])
    print("  3. Run: " + command)


# ---------------------------------------------------------------------------
# Generate: run CMA-ES from config
# ---------------------------------------------------------------------------

def authored_spheres(link_cfg: dict) -> list[tuple[np.ndarray, float]]:
    """Return a link's hand-authored spheres, which generation writes unchanged.

    A link declares either ``mesh`` (spheres fitted by CMA-ES) or ``spheres`` (a list of
    ``{center: [x, y, z], radius: r}`` in the link frame, metres), never both.

    Raises:
        ValueError: If the link also names a mesh, or a sphere is not a mapping of exactly
            ``center`` and ``radius``, has no finite 3-vector centre or no positive finite radius.
    """
    link_name = link_cfg['name']
    if 'mesh' in link_cfg:
        raise ValueError(f"link {link_name!r} declares both a mesh to fit and authored spheres")
    entries = link_cfg['spheres']
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"link {link_name!r}: spheres must be a nonempty list")
    spheres = []
    for i, entry in enumerate(entries):
        where = f"link {link_name!r} sphere {i + 1}"
        keys = "the keys center and radius"
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: needs exactly {keys}, got {_shown(entry)}")
        if set(entry) != {'center', 'radius'}:
            raise ValueError(f"{where}: needs exactly {keys}, got {sorted(map(str, entry))}")
        center, radius = entry['center'], entry['radius']
        if not isinstance(center, list) or len(center) != 3:
            raise ValueError(f"{where}: center must be 3 finite numbers, got {_shown(center)}")
        for coordinate in center:
            if not _is_finite_number(coordinate):
                raise ValueError(
                    f"{where}: center must be 3 finite numbers, got {_shown(coordinate)}")
        if not _is_finite_number(radius) or radius <= 0:
            raise ValueError(f"{where}: radius must be a positive number, got {_shown(radius)}")
        spheres.append((np.asarray(center, dtype=float), float(radius)))
    return spheres


def _is_finite_number(value: object) -> bool:
    # YAML reads `true` as a bool, which is an int to isinstance; a sphere dimension never is one.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _shown(value: object) -> str:
    """Name a rejected config value; a nested one by its type, which stays short under aliases."""
    if isinstance(value, str):
        # YAML 1.1 reads a float only with a dot, so `1e-3` arrives as text.
        return f"{value!r} (YAML reads an exponent without a dot as text: write 1.0e-3, not 1e-3)"
    if isinstance(value, list):
        return f"a list of {len(value)}"
    if isinstance(value, dict):
        return "a mapping"
    return repr(value)


_SOURCE_HINT = "source_urdf must name the robot URDF without generated sphere links"


def validate_sphere_names(
    names: list[tuple[str, str]],
    source_links: set[str],
    source_joints: set[str],
    validate_usd: bool,
) -> None:
    """Reject sphere names incompatible with the source robot or requested USD output.

    Args:
        names: Sphere link (the USD frame) and joint names, as from ``sphere_names``.
        source_links: Existing robot link names; empty without ``source_urdf``.
        source_joints: Existing robot joint names; empty without ``source_urdf``.
        validate_usd: Whether frame names must be valid USD identifiers.

    Raises:
        ValueError: If a generated name collides or a USD frame name is invalid.
    """
    for frame, joint in names:
        if frame in source_links:
            raise ValueError(f"sphere link {frame!r} already exists in source_urdf; {_SOURCE_HINT}")
        if joint in source_joints:
            raise ValueError(f"sphere joint {joint!r} already exists in source_urdf; {_SOURCE_HINT}")
        if validate_usd:
            from pxr import Sdf

            if not Sdf.Path.IsValidIdentifier(frame):
                raise ValueError(f"Invalid collision sphere frame for USD: {frame!r}")


def run_generate(args: argparse.Namespace) -> None:
    """Run sphere generation from an existing config."""
    config_path = os.path.abspath(args.config)
    config_dir = str(args.models_dir)

    with open(config_path) as f:
        config = yaml.safe_load(f)
    if 'fabric_params_yaml' in config:
        raise ValueError("Sphere generation now uses collision_spheres_usd instead of fabric_params_yaml")

    mesh_dir = os.path.join(config_dir, config.get('mesh_dir', '.'))
    overlap_threshold = config.get('prune_overlap_ratio', 0.85)
    cmaes_defaults = config.get('cmaes_defaults', {})

    groups = config.get('groups', [])
    if args.groups:
        groups = [g for g in groups if g['name'] in args.groups]
        if not groups:
            avail = [g['name'] for g in config.get('groups', [])]
            print("ERROR: no matching groups. Available: %s" % avail)
            sys.exit(1)

    output_urdf = config.get('output_urdf', 'collision_spheres.urdf')
    output_path = os.path.join(config_dir, output_urdf)

    total_links = sum(len(g.get('links', [])) for g in groups)
    print("Processing %d links across %d groups (each link in a subprocess)..." %
          (total_links, len(groups)))

    all_elements = []
    group_comments = {}
    link_count = 0
    seen_links = set()
    source_links: set[str] = set()
    source_joints: set[str] = set()
    validate_usd = 'collision_spheres_usd' in config
    authored_elements: dict[str, list[tuple[ET.Element, ET.Element, str, float]]] = {}

    if 'source_urdf' in config:
        if Path(config['source_urdf']).is_absolute():
            raise ValueError(
                f"source_urdf must be relative to --models-dir, got {config['source_urdf']!r}")
        source_path = Path(config_dir) / config['source_urdf']
        source_robot = ET.parse(source_path).getroot()
        # samefile also catches a hard link, which write_urdf would write through.
        if os.path.exists(output_path) and os.path.samefile(output_path, source_path):
            raise ValueError(
                f"output_urdf {output_urdf!r} would overwrite source_urdf {config['source_urdf']!r}")
        source_links = {link.attrib['name'] for link in source_robot.findall('link')}
        source_joints = {joint.attrib['name'] for joint in source_robot.findall('joint')}

    # Every selected link is checked before any expensive mesh fitting starts. A fit's sphere
    # count is unknown until it runs, so a fitted link is checked for every count it may produce.
    for group in groups:
        for link_cfg in group.get('links', []):
            link_name = link_cfg['name']
            if link_name in seen_links:
                raise ValueError(f"link {link_name!r} appears twice in {config_path}")
            seen_links.add(link_name)
            if 'spheres' not in link_cfg:
                names = sphere_names(link_name, group.get('max_spheres', MAX_SPHERES))
                validate_sphere_names(names, source_links, source_joints, validate_usd)
                continue
            if 'source_urdf' not in config:
                raise ValueError("Authored spheres require source_urdf relative to --models-dir")
            if link_name not in source_links:
                raise ValueError(f"unknown authored parent link {link_name!r} in source_urdf")
            spheres = authored_spheres(link_cfg)
            validate_sphere_names(
                sphere_names(link_name, len(spheres)), source_links, source_joints, validate_usd)
            authored_elements[link_name] = build_urdf_elements(
                link_name, spheres, preserve_precision=True)

    for group in groups:
        group_name = group['name']
        links = group.get('links', [])
        min_s = group.get('min_spheres', 1)
        max_s = group.get('max_spheres', MAX_SPHERES)
        pad = group.get('padding', 0.0)
        comment = ("%s: %d links, K=[%d,%d], padding=%s" %
                   (group_name, len(links), min_s, max_s, pad))
        group_comments[group_name] = comment
        print("\n=== Group: %s (%d links) ===" % (group_name, len(links)))

        # Support padding_fraction at group level as fallback
        pad_frac = group.get('padding_fraction', None)

        group_elements = []
        for link_cfg in links:
            link_name = link_cfg['name']
            if 'spheres' in link_cfg:
                elements = authored_elements[link_name]
                link_count += 1
                print("  [%d/%d] %s: %d authored spheres" %
                      (link_count, total_links, link_name, len(elements)))
                group_elements.extend(elements)
                continue
            mesh_file = link_cfg['mesh']
            mesh_path = resolve_mesh_path(mesh_file, mesh_dir, config_dir)
            if mesh_path is None:
                print("  ERROR: mesh not found: %s" % mesh_file)
                sys.exit(1)

            # Per-link padding overrides group padding
            if 'padding' in link_cfg:
                link_pad = link_cfg['padding']
            elif pad_frac is not None:
                link_pad = pad_frac * compute_bbox_diagonal(mesh_path)
            else:
                link_pad = pad

            link_count += 1
            print("  [%d/%d] %s (pad=%.4f) ..." %
                  (link_count, total_links, link_name, link_pad),
                  end=" ", flush=True)

            spheres = run_sphere_gen_subprocess(
                mesh_path, min_s, max_s, link_pad, cmaes_defaults)

            # Prune mostly-contained spheres
            n_before = len(spheres)
            spheres = prune_contained_spheres(spheres, overlap_threshold)
            n_pruned = n_before - len(spheres)

            print("%d spheres" % len(spheres), end="")
            if n_pruned:
                print(" (pruned %d)" % n_pruned, end="")
            print()
            for i, (center, radius) in enumerate(spheres):
                print("    sphere%d: (%.4f, %.4f, %.4f) r=%.4f" %
                      (i+1, center[0], center[1], center[2], radius))

            group_elements.extend(build_urdf_elements(link_name, spheres))

        all_elements.append((group_name, group_elements))

    all_frames, all_radii = collect_frames_and_radii(all_elements)
    print_yaml_config(all_frames, all_radii)

    if args.dry_run:
        print("\nDry run - no files written.")
        return

    # Write collision spheres URDF
    write_urdf(all_elements, group_comments, output_path)

    # Store the ordered authoring geometry in USD.
    if 'collision_spheres_usd' in config:
        from fabrics_sim.utils.usd_collision_spheres import write_collision_sphere_source

        source_path = os.path.normpath(os.path.join(config_dir, config['collision_spheres_usd']))
        spheres = dict(zip(all_frames, all_radii, strict=True))
        write_collision_sphere_source(source_path, spheres)

    # Compile xacro
    if not args.no_xacro and 'xacro' in config:
        print("\nCompiling xacro:")
        if not run_xacro(config['xacro'], config_dir):
            print("ERROR: xacro compilation failed")
            sys.exit(1)
        print("Xacro compilation complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Collision pairs: auto-discover via Sobol sampling
# ---------------------------------------------------------------------------

_mesh_containment_kernel = None

def _get_mesh_containment_kernel():
    """Lazily define the warp kernel (wp must be imported first)."""
    global _mesh_containment_kernel
    if _mesh_containment_kernel is not None:
        return _mesh_containment_kernel
    import warp as wp

    @wp.kernel
    def kernel(
            query_points: wp.array(dtype=wp.vec3, ndim=1),
            mesh_id: wp.uint64,
            inside: wp.array(dtype=wp.int32, ndim=1)):
        tid = wp.tid()
        p = query_points[tid]
        query = wp.mesh_query_point_sign_winding_number(mesh_id, p, 1.0e6)
        if query.result and query.sign < 0.0:
            inside[tid] = 1

    _mesh_containment_kernel = kernel
    return kernel


def _find_original_mesh(link_name, original_mesh_dir):
    """Search for an original (non-convex-hull) mesh in a directory tree.

    Looks for patterns like:
        <dir>/*/<link_name>/original/<link_name>.stl
    :return: path str or None
    """
    if not original_mesh_dir:
        return None
    import glob
    patterns = [
        os.path.join(original_mesh_dir, '**', link_name, 'original', link_name + '.stl'),
        os.path.join(original_mesh_dir, '**', link_name, 'original', link_name + '.STL'),
    ]
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    return None


def _filter_by_mesh_collision(check_link_pairs, fabric, num_samples, batch_size,
                              device, lower, upper, original_mesh_dir=None):
    """Remove link pairs whose actual meshes never intersect.

    For each candidate pair, samples joint configs and checks whether any vertex
    of mesh A lies inside mesh B (or vice versa) using warp's BVH-accelerated
    mesh_query_point_sign_winding_number. Works correctly on non-convex watertight meshes.

    Multi-component meshes (e.g. CAD exports with screws/panels) are split into
    individual watertight components. A point inside ANY component counts as inside.

    :param original_mesh_dir: optional path to directory tree containing original
        (non-convex-hull) meshes. Searched for <link>/original/<link>.stl.
        Falls back to URDF collision meshes if not found.
    """
    import xml.etree.ElementTree as ET

    import numpy as np
    import torch
    import trimesh
    import warp as wp

    if not check_link_pairs:
        return check_link_pairs

    # Build link -> collision mesh path from URDF
    tree = ET.parse(fabric.urdf_path)
    urdf_dir = os.path.dirname(fabric.urdf_path)
    link_mesh_path = {}
    for link_elem in tree.findall('.//link'):
        name = link_elem.get('name')
        col = link_elem.find('.//collision/geometry/mesh')
        if col is not None:
            # Try original mesh first, fall back to URDF collision mesh
            orig = _find_original_mesh(name, original_mesh_dir)
            if orig:
                link_mesh_path[name] = orig
            else:
                link_mesh_path[name] = os.path.join(urdf_dir, col.get('filename'))

    # Collect unique links
    unique_links = set()
    for la, lb in check_link_pairs:
        unique_links.add(la)
        unique_links.add(lb)

    # Load meshes into warp Mesh objects (BVH built automatically).
    # For each link, we store a list of warp meshes (one per watertight component)
    # and the combined vertices as a torch tensor for FK transformation.
    #
    # Strategy: prefer original (non-convex-hull) meshes when available, then split
    # into watertight components so warp's winding number query is reliable.
    link_mesh_data = {}
    for link_name in unique_links:
        if link_name not in link_mesh_path:
            continue
        mesh = trimesh.load(link_mesh_path[link_name])

        # Split into components; keep only watertight ones for containment queries
        components = mesh.split() if not mesh.is_watertight else [mesh]
        wt_components = [c for c in components if c.is_watertight and len(c.faces) >= 4]

        if not wt_components:
            # Fall back to convex hull of the whole mesh (always watertight)
            wt_components = [mesh.convex_hull]

        wp_meshes = []
        for comp in wt_components:
            verts_np = np.array(comp.vertices, dtype=np.float32)
            faces_np = np.array(comp.faces.flatten(), dtype=np.int32)
            wp_meshes.append(wp.Mesh(
                points=wp.array(verts_np, dtype=wp.vec3, device=device),
                indices=wp.array(faces_np, dtype=wp.int32, device=device)))

        # Combined vertices from all components (used for "is A inside B" queries)
        all_verts = np.concatenate([np.array(c.vertices, dtype=np.float32)
                                    for c in wt_components], axis=0)

        n_wt = len(wt_components)
        n_ch = len(components) - n_wt
        if len(components) > 1:
            print("  %s: %d components (%d watertight, %d skipped)" %
                  (link_name, len(components), n_wt, n_ch))

        link_mesh_data[link_name] = {
            'wp_meshes': wp_meshes,  # list of warp Mesh (one per component)
            'vertices': torch.tensor(all_verts, dtype=torch.float32, device=device),
        }

    # Get link indices for FK
    body_point_taskmap = fabric.get_taskmap("body_points")
    kin = body_point_taskmap.robot_kinematics
    link_index_map = {name: kin.get_link_index(name) for name in unique_links
                      if name in kin.link_index_map}
    q_reorder = body_point_taskmap._q_reorder

    print("\nMesh-mesh collision verification (%d pairs, %d samples)..." %
          (len(check_link_pairs), num_samples))

    num_joints = len(lower)
    sobol = torch.quasirandom.SobolEngine(dimension=num_joints, scramble=True, seed=123)
    pair_collides = [False] * len(check_link_pairs)

    def quat_to_rotmat(quat):
        x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        R = torch.zeros(quat.shape[0], 3, 3, device=quat.device)
        R[:, 0, 0] = 1 - 2*(y*y + z*z)
        R[:, 0, 1] = 2*(x*y - w*z)
        R[:, 0, 2] = 2*(x*z + w*y)
        R[:, 1, 0] = 2*(x*y + w*z)
        R[:, 1, 1] = 1 - 2*(x*x + z*z)
        R[:, 1, 2] = 2*(y*z - w*x)
        R[:, 2, 0] = 2*(x*z - w*y)
        R[:, 2, 1] = 2*(y*z + w*x)
        R[:, 2, 2] = 1 - 2*(x*x + y*y)
        return R

    def check_verts_inside_mesh(verts_world, target_pos, target_rot, target_mesh_data):
        """Check if any world-frame vertices are inside a target mesh.
        Transform vertices to target's local frame, then query each watertight
        component via warp. A vertex is considered inside if it's inside ANY component.
        :param verts_world: (n, V, 3) vertices in world frame
        :param target_pos: (n, 3)
        :param target_rot: (n, 3, 3)
        :param target_mesh_data: dict with 'wp_meshes' (list of warp Mesh per component)
        :return: (n,) bool tensor, True if any vertex inside at that sample
        """
        n_samples = verts_world.shape[0]
        n_verts = verts_world.shape[1]
        # Transform to target local frame: local = R^T @ (world - pos)
        local_v = torch.einsum('nji,nvj->nvi', target_rot,
                               verts_world - target_pos.unsqueeze(1))  # (n, V, 3)

        # Flatten for warp kernel: (n*V,)
        flat_points = local_v.reshape(-1, 3).contiguous()
        wp_points = wp.from_torch(flat_points, dtype=wp.vec3)

        # Query each component; union results (inside ANY component = inside)
        inside_any = torch.zeros(n_samples * n_verts, dtype=torch.int32, device=device)
        containment_kernel = _get_mesh_containment_kernel()
        for wp_mesh in target_mesh_data['wp_meshes']:
            inside_flags = wp.zeros(n_samples * n_verts, dtype=wp.int32, device=device)
            wp.launch(kernel=containment_kernel,
                      dim=n_samples * n_verts,
                      inputs=[wp_points, wp_mesh.id],
                      outputs=[inside_flags],
                      device=device)
            inside_any |= wp.to_torch(inside_flags)

        # Reshape and check: any vertex inside per sample
        return inside_any.reshape(n_samples, n_verts).any(dim=1)  # (n,)

    total_batches = (num_samples + batch_size - 1) // batch_size
    import time
    t0 = time.time()

    for bi in range(total_batches):
        n = min(batch_size, num_samples - bi * batch_size)
        q = lower + (upper - lower) * sobol.draw(n).to(device)
        q_kin = q[:, q_reorder] if q_reorder is not None else q

        kin.eval(wp.from_torch(q_kin), jacobians=False)
        transforms = kin.batch_link_transforms_torch[:n]

        for pi, (la, lb) in enumerate(check_link_pairs):
            if pair_collides[pi]:
                continue
            if la not in link_mesh_data or lb not in link_mesh_data:
                pair_collides[pi] = True  # can't verify, keep pair
                continue
            if la not in link_index_map or lb not in link_index_map:
                pair_collides[pi] = True
                continue

            t_a = transforms[:, link_index_map[la]]
            t_b = transforms[:, link_index_map[lb]]
            pos_a, rot_a = t_a[:, :3], quat_to_rotmat(t_a[:, 3:])
            pos_b, rot_b = t_b[:, :3], quat_to_rotmat(t_b[:, 3:])

            # A's vertices in world frame
            va_world = torch.einsum('nij,vj->nvi', rot_a,
                                    link_mesh_data[la]['vertices']) + pos_a.unsqueeze(1)
            # B's vertices in world frame
            vb_world = torch.einsum('nij,vj->nvi', rot_b,
                                    link_mesh_data[lb]['vertices']) + pos_b.unsqueeze(1)

            # Check both directions
            a_in_b = check_verts_inside_mesh(va_world, pos_b, rot_b, link_mesh_data[lb])
            if a_in_b.any():
                pair_collides[pi] = True
                continue
            b_in_a = check_verts_inside_mesh(vb_world, pos_a, rot_a, link_mesh_data[la])
            if b_in_a.any():
                pair_collides[pi] = True

        if (bi + 1) % max(1, total_batches // 10) == 0:
            n_verified = sum(pair_collides)
            elapsed = time.time() - t0
            print("  batch %d/%d: %d/%d pairs verified colliding (%.0f samples/sec)" %
                  (bi + 1, total_batches, n_verified, len(check_link_pairs),
                   (bi + 1) * batch_size / elapsed))

        if all(pair_collides):
            break

    filtered = [pair for pair, collides in zip(check_link_pairs, pair_collides) if collides]
    removed = len(check_link_pairs) - len(filtered)
    print("\nMesh collision filter: %d pairs kept, %d removed (meshes never intersect)" %
          (len(filtered), removed))
    if removed > 0:
        for pair, collides in zip(check_link_pairs, pair_collides):
            if not collides:
                print("  Removed: %s vs %s" % (pair[0], pair[1]))

    return filtered


def run_collision_pairs(args):
    """Auto-discover collision link pairs by sampling configurations and checking
    sphere-sphere distances. Outputs check_link_pairs for collision_rules."""
    import torch

    from fabrics_sim.fabrics.global_fabric import GlobalFabric


    robot_config = args.robot + ".yaml"
    device = "cuda:0"
    batch_size = args.batch_size
    num_samples = args.num_samples
    adjacent_hops = args.adjacent_hops
    min_freq = args.min_collision_freq
    max_freq = args.max_collision_freq

    print("Loading fabric for %s (batch_size=%d)..." % (args.robot, batch_size))

    fabric = GlobalFabric(robot_config, batch_size, device, 0.01,
                          graph_capturable=False)

    num_joints = fabric.num_joints
    lower = fabric.lower_joint_limits()
    upper = fabric.upper_joint_limits()

    from fabrics_sim.utils.urdf_utils import (
        build_children_map_from_urdf,
        compute_link_hop_distance,
        get_parent_link_for_sphere,
    )

    collision_sphere_frames = fabric._collision_sphere_frames
    sphere_radii = torch.tensor(fabric.collision_sphere_radii, device=device)
    num_spheres = len(collision_sphere_frames)
    body_point_taskmap = fabric.get_taskmap("body_points")

    # URDF tree
    children_map, parent_map, joint_type_map = build_children_map_from_urdf(fabric.urdf_path)
    link_to_bp = fabric._ensure_link_to_bp()

    # sphere -> parent link, body part
    sphere_links = [get_parent_link_for_sphere(f, link_to_bp)
                    for f in collision_sphere_frames]
    sphere_bp = [None] * num_spheres
    for bp_name, indices in fabric._body_part_sphere_indices.items():
        for si in indices:
            sphere_bp[si] = bp_name

    hand_bp_names = set(bp['name'] for bp in fabric._body_parts
                        if bp.get('type') == 'hand')

    # Precompute hop distances between all link pairs that have spheres
    unique_links = list(set(l for l in sphere_links if l))
    hop_cache = {}
    for i, la in enumerate(unique_links):
        for lb in unique_links[i:]:
            d = compute_link_hop_distance(la, lb, children_map, parent_map, joint_type_map)
            hop_cache[(la, lb)] = d
            hop_cache[(lb, la)] = d

    print("  %d joints, %d spheres, %d unique links with spheres" %
          (num_joints, num_spheres, len(unique_links)))
    print("  Hand body parts: %s" % sorted(hand_bp_names))

    min_separation = args.min_separation

    # Build link-pair index mapping for vectorized tracking
    # Upper triangle sphere pairs -> link pair index
    triu_i, triu_j = torch.triu_indices(num_spheres, num_spheres, offset=1,
                                         device=device)
    n_utri = len(triu_i)

    link_pair_to_idx = {}
    idx_to_link_pair = []
    sp_to_lp = torch.full((n_utri,), -1, dtype=torch.long, device=device)

    for k in range(n_utri):
        si, sj = triu_i[k].item(), triu_j[k].item()
        bp_a, bp_b = sphere_bp[si], sphere_bp[sj]
        if bp_a == bp_b:
            continue
        la, lb = sphere_links[si], sphere_links[sj]
        if not la or not lb:
            continue
        key = tuple(sorted([la, lb]))
        if key not in link_pair_to_idx:
            link_pair_to_idx[key] = len(idx_to_link_pair)
            idx_to_link_pair.append(key)
        sp_to_lp[k] = link_pair_to_idx[key]

    n_link_pairs = len(idx_to_link_pair)

    # Build membership matrix: (n_utri, n_link_pairs)
    lp_membership = torch.zeros(n_utri, n_link_pairs, dtype=torch.float32,
                                device=device)
    for k in range(n_utri):
        lp_idx = sp_to_lp[k].item()
        if lp_idx >= 0:
            lp_membership[k, lp_idx] = 1.0

    r_sum = sphere_radii.unsqueeze(0) + sphere_radii.unsqueeze(1)

    # Precompute r_sum for upper triangle sphere pairs
    r_sum_utri = r_sum[triu_i, triu_j]  # (n_utri,)

    print("  %d upper-tri sphere pairs, %d cross-body link pairs" %
          (n_utri, n_link_pairs))

    # Track per link pair: collision count and max signed distance seen
    link_pair_collision_count = torch.zeros(n_link_pairs, dtype=torch.long,
                                            device=device)
    link_pair_max_signed_dist = torch.full((n_link_pairs,), -1e10,
                                           dtype=torch.float32, device=device)

    # Sobol sampling
    print("\nSampling %d configs (batch_size=%d)..." % (num_samples, batch_size))
    sobol = torch.quasirandom.SobolEngine(dimension=num_joints, scramble=True)
    total_batches = (num_samples + batch_size - 1) // batch_size
    total_samples_processed = 0

    import time
    t0 = time.time()

    for bi in range(total_batches):
        n = min(batch_size, num_samples - bi * batch_size)
        q = lower + (upper - lower) * sobol.draw(n).to(device)
        total_samples_processed += n

        with torch.no_grad():
            sphere_pos, _ = body_point_taskmap(q, None)
            sphere_pos = sphere_pos.reshape(n, num_spheres, 3)

        # Pairwise distances for upper triangle
        diff = sphere_pos[:, triu_i] - sphere_pos[:, triu_j]  # (n, n_utri, 3)
        dist_utri = torch.norm(diff, dim=2)  # (n, n_utri)

        # Signed distance: dist - r_sum (positive = separated, negative = overlapping)
        signed_dist = dist_utri - r_sum_utri.unsqueeze(0)  # (n, n_utri)

        # Collision: signed_dist < 0
        colliding = (signed_dist < 0).float()  # (n, n_utri)

        # Per link pair: any sphere pair colliding per sample
        # (n, n_utri) @ (n_utri, n_link_pairs) -> (n, n_link_pairs)
        any_collision = torch.mm(colliding, lp_membership) > 0  # (n, n_link_pairs)
        link_pair_collision_count += any_collision.sum(dim=0).long()

        # Per link pair: max signed distance across all its sphere pairs per sample
        # For each link pair, take the max signed dist among its sphere pairs
        # Use the membership matrix: replace non-member entries with -inf
        # signed_dist: (n, n_utri), lp_membership: (n_utri, n_link_pairs)
        # For each link pair, we want max over samples of max over its sphere pairs
        sd_expanded = signed_dist.unsqueeze(2)  # (n, n_utri, 1)
        mask = lp_membership.unsqueeze(0)  # (1, n_utri, n_link_pairs)
        masked_sd = sd_expanded * mask + (1 - mask) * (-1e10)  # (n, n_utri, n_link_pairs)
        max_sd_per_sample = masked_sd.max(dim=1).values  # (n, n_link_pairs)
        batch_max = max_sd_per_sample.max(dim=0).values  # (n_link_pairs,)
        link_pair_max_signed_dist = torch.max(link_pair_max_signed_dist, batch_max)

        if (bi + 1) % max(1, total_batches // 10) == 0:
            elapsed = time.time() - t0
            rate = total_samples_processed / elapsed
            print("  batch %d/%d (%.0f samples/sec)" %
                  (bi + 1, total_batches, rate))

    # Move to CPU for reporting
    collision_counts = link_pair_collision_count.cpu()
    max_signed_dists = link_pair_max_signed_dist.cpu()

    # Filter and report
    print("\nLink-pair analysis (%d samples):" % total_samples_processed)
    print("%-28s %-28s %8s %6s %8s  %s" %
          ("Link A", "Link B", "Collide", "Freq", "MaxSep", "Status"))
    print("-" * 100)

    # Sort by collision count descending
    sorted_indices = collision_counts.argsort(descending=True)

    check_link_pairs = []
    for idx in sorted_indices:
        idx = idx.item()
        la, lb = idx_to_link_pair[idx]
        count = collision_counts[idx].item()
        freq = float(count) / total_samples_processed
        max_sep = max_signed_dists[idx].item()
        hops = hop_cache.get((la, lb), float('inf'))
        bp_a = link_to_bp.get(la, '?')
        bp_b = link_to_bp.get(lb, '?')

        # Determine status
        if hops <= adjacent_hops:
            status = "SKIP (adjacent, %d hop)" % hops
        elif bp_a in hand_bp_names and bp_b in hand_bp_names and bp_a == bp_b:
            status = "SKIP (same hand)"
        elif freq > max_freq:
            status = "SKIP (always colliding, %.1f%%)" % (freq * 100)
        elif max_sep < min_separation:
            status = "SKIP (never separates, max_sep=%.4f < %.4f)" % (max_sep, min_separation)
        elif freq < min_freq:
            status = "SKIP (rare, %.3f%%)" % (freq * 100)
        else:
            status = "CHECK"
            check_link_pairs.append([la, lb])

        if count > 0 or hops <= adjacent_hops:
            print("  %-26s %-26s %7d  %5.1f%% %7.4f  %s" %
                  (la, lb, count, freq * 100, max_sep, status))

    print("\n%d link pairs to check (of %d discovered):" %
          (len(check_link_pairs), n_link_pairs))

    # -------------------------------------------------------------------
    # Mesh-mesh collision verification: remove pairs where the actual
    # convex hull meshes never intersect across all sampled configs.
    # Uses convex hull containment: vertex of mesh A inside mesh B's
    # half-planes means intersection.
    # -------------------------------------------------------------------
    check_link_pairs = _filter_by_mesh_collision(
        check_link_pairs, fabric, num_samples, batch_size, device,
        lower, upper, original_mesh_dir=args.original_mesh_dir)

    # Output YAML
    print("\n# Suggested collision_rules YAML:")
    print("collision_rules:")
    print("    check_link_pairs:")
    for la, lb in check_link_pairs:
        print('        - ["%s", "%s"]' % (la, lb))

    # Optionally update fabric params YAML
    if args.fabric_params_yaml:
        yaml_path = os.path.abspath(args.fabric_params_yaml)
        _update_collision_rules_in_yaml(yaml_path, check_link_pairs)


def _update_collision_rules_in_yaml(yaml_path, check_link_pairs):
    """Replace collision_rules (or legacy collision_link_prefix_pairs) in
    fabric params YAML using targeted text replacement to preserve formatting.
    """
    with open(yaml_path, 'r') as f:
        content = f.read()

    # Build the new collision_rules block
    indent = '        '  # 8 spaces to match body_repulsion children
    lines = ['collision_rules:']
    lines.append(indent + '    check_link_pairs:')
    for la, lb in check_link_pairs:
        lines.append(indent + '        - ["%s", "%s"]' % (la, lb))
    new_block = '\n'.join(indent + l if i == 0 else l
                          for i, l in enumerate(lines))

    # Pattern 1: replace existing collision_rules block
    # Match from "collision_rules:" through all deeper-indented lines,
    # stopping at a line with equal or less indentation
    rules_pattern = re.compile(
        r'^(\s*)collision_rules:\s*\n'
        r'(?:\1\s+[^\n]*\n)*',  # lines indented deeper than collision_rules
        re.MULTILINE)

    if rules_pattern.search(content):
        content = rules_pattern.sub(new_block + '\n', content)
    else:
        # Pattern 2: replace legacy collision_sphere_pairs + collision_link_prefix_pairs
        legacy_pattern = re.compile(
            r'^(\s*)collision_sphere_pairs:\s*\[\]\s*\n'
            r'(?:\1\s+[^\n]*\n)*'  # any continuation lines
            r'\1collision_link_prefix_pairs:\s*\n'
            r'(?:\1\s+[^\n]*\n)*',  # all the prefix pair lines
            re.MULTILINE)

        if legacy_pattern.search(content):
            content = legacy_pattern.sub(new_block + '\n', content)
        else:
            # Pattern 3: insert after collision_sphere_radii block
            radii_end = re.compile(
                r'(collision_sphere_radii:\s*\n'
                r'(?:\s+[^\n]*\n)*)',
                re.MULTILINE)
            m = radii_end.search(content)
            if m:
                insert_pos = m.end()
                content = content[:insert_pos] + new_block + '\n' + content[insert_pos:]
            else:
                print("WARNING: could not find insertion point in %s" % yaml_path)
                return

    with open(yaml_path, 'w') as f:
        f.write(content)

    print("Updated collision rules in: %s" % yaml_path)


def main() -> None:
    from fabrics_sim.utils.path_utils import writable_models_directory

    parser = argparse.ArgumentParser(
        description="Generate collision spheres for a robot.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command")

    # init subcommand
    init_parser = subparsers.add_parser(
        "init",
        help="Auto-discover links from URDF and generate a config file")
    init_parser.add_argument("--urdf", required=True,
                             help="Path to robot URDF")
    init_parser.add_argument("--output_config", required=True,
                             help="Path to write the generated config YAML")
    init_parser.add_argument("--models-dir", type=writable_models_directory, required=True,
                             help="Writable model-tree root containing the URDF; the config's "
                                  "paths are written relative to it")

    # generate subcommand
    gen_parser = subparsers.add_parser(
        "generate",
        help="Run CMA-ES sphere generation from a config file")
    gen_parser.add_argument("--models-dir", type=writable_models_directory, required=True,
                            help="Writable model-tree root the config's paths are relative to")
    gen_parser.add_argument("config",
                            help="Path to sphere generation YAML config")
    gen_parser.add_argument("--dry_run", action="store_true",
                            help="Print results without writing files")
    gen_parser.add_argument("--groups", nargs="*", default=None,
                            help="Only run these groups (default: all)")
    gen_parser.add_argument("--no_xacro", action="store_true",
                            help="Skip xacro compilation")

    # collision_pairs subcommand
    cp_parser = subparsers.add_parser(
        "collision_pairs",
        help="Auto-discover collision pairs via Sobol sampling")
    cp_parser.add_argument("--robot", required=True,
                           help="Robot config name (e.g. rizon4s_sharpa)")
    cp_parser.add_argument("--num_samples", type=int, default=100000,
                           help="Number of Sobol samples (default: 100000)")
    cp_parser.add_argument("--batch_size", type=int, default=1000,
                           help="FK batch size (default: 1000)")
    cp_parser.add_argument("--adjacent_hops", type=int, default=1,
                           help="Exclude links within N hops (default: 1)")
    cp_parser.add_argument("--min_collision_freq", type=float, default=0.001,
                           help="Min fraction of samples with collision to "
                                "include a link pair (default: 0.001 = 0.1%%)")
    cp_parser.add_argument("--max_collision_freq", type=float, default=0.95,
                           help="Max fraction of samples with collision — pairs "
                                "above this always collide and are excluded "
                                "(default: 0.95 = 95%%)")
    cp_parser.add_argument("--min_separation", type=float, default=0.05,
                           help="Min signed distance (meters) a link pair must "
                                "achieve in at least one sample to be included. "
                                "Pairs that never separate beyond this are excluded. "
                                "(default: 0.05 = 5cm)")
    cp_parser.add_argument("--fabric_params_yaml", default=None,
                           help="Path to fabric params YAML to update")
    cp_parser.add_argument("--original_mesh_dir", default=None,
                           help="Directory tree with original (non-convex-hull) meshes. "
                                "Searched for <link>/original/<link>.stl per link. "
                                "Falls back to URDF collision meshes if not found.")

    args = parser.parse_args()

    if args.command == "init":
        try:
            generate_init_config(args.urdf, args.output_config, args.models_dir)
        except ValueError as error:
            init_parser.error(str(error))
    elif args.command == "generate":
        run_generate(args)
    elif args.command == "collision_pairs":
        run_collision_pairs(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
