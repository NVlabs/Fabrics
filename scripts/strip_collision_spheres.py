"""Strip body-point collision-sphere + fabric-only task frames from a URDF.

The fabric needs the body-point sphere and palm/control-point FK frames inside
the master URDF to compute their world positions at runtime. The USD doesn't —
they are fabric-only task frames that the fabrics-delta re-bakes as pure-visual
offset frames, so if the base USD keeps them as real jointed links they show up
as (dead) fixed joints and add articulation links. This script writes a parallel
URDF with sphere/control/task links and joints removed, suitable for USD
generation. Fabric-only task frames are authored by build_fabrics_delta.py as
non-physics offset Xforms.

Usage:
    python scripts/strip_collision_spheres.py \
        --in  $MODELS_DIR/urdf/droid/droid_robotiq.urdf \
        --out $MODELS_DIR/urdf/droid/droid_robotiq_no_spheres.urdf
"""
import argparse
import re
import xml.etree.ElementTree as ET

p = argparse.ArgumentParser()
p.add_argument("--in", dest="src", required=True)
p.add_argument("--out", dest="dst", required=True)
args = p.parse_args()

with open(args.src) as f:
    txt = f.read()

n_links_before = len(re.findall(r"<link\s+name=", txt))
n_joints_before = len(re.findall(r"<joint\s+name=", txt))

# Self-closing sphere links: <link name="..._sphereN" />
txt = re.sub(
    r'\s*<link\s+name="[^"]*_sphere\d+"\s*/>\s*',
    '\n  ',
    txt,
)
# Block-form sphere links: <link name="..._sphereN">...</link>
txt = re.sub(
    r'\s*<link\s+name="[^"]*_sphere\d+"\s*>.*?</link>\s*',
    '\n  ',
    txt,
    flags=re.DOTALL,
)
# Sphere joints: <joint name="..._sphereN" ...>...</joint>
txt = re.sub(
    r'\s*<joint\s+name="[^"]*sphere[^"]*"[^>]*>.*?</joint>\s*',
    '\n  ',
    txt,
    flags=re.DOTALL,
)
# Palm/control-point links (e.g. l_palm_ctrl, l_palm_x, middle_left_palm):
# fabric task frames re-baked as visual offset frames by build_fabrics_delta,
# so the base USD must not carry them as real jointed links.
fabric_only_link = (
    r'(?:[^"]*ctrl[^"]*|'
    r'(?:middle_left_palm|middle_right_palm)|'
    r'[lr]_palm_[xyz](?:_neg)?|'
    r'right_hand_(?:middle|thumb)_tip)'
)
fabric_only_joint = (
    r'(?:[^"]*ctrl[^"]*|'
    r'(?:middle_left_palm|middle_right_palm)_joint|'
    r'[lr]_palm_[xyz](?:_neg)?_joint|'
    r'right_hand_(?:middle|thumb)_tip_joint)'
)
txt = re.sub(rf'\s*<link\s+name="{fabric_only_link}"\s*/>\s*', '\n  ', txt)
txt = re.sub(
    rf'\s*<link\s+name="{fabric_only_link}"\s*>.*?</link>\s*',
    '\n  ',
    txt,
    flags=re.DOTALL,
)
# Palm/control-point joints: <joint name="..._ctrl..." ...>...</joint>
txt = re.sub(
    rf'\s*<joint\s+name="{fabric_only_joint}"[^>]*>.*?</joint>\s*',
    '\n  ',
    txt,
    flags=re.DOTALL,
)
# Cleanup helper comments that referred to the spheres
txt = re.sub(r'\s*<!--\s*Sphere link\s*-->\s*', '\n  ', txt)
txt = re.sub(
    r'\s*<!--\s*Collision spheres\.\s*Auto-generated[^>]*-->\s*',
    '\n  ',
    txt,
)
txt = re.sub(
    r'\s*<!--\s*(?:housing|knuckle|outer_finger|inner_finger):[^>]*-->\s*',
    '\n  ',
    txt,
)
# Collapse runs of blank lines created by the substitutions
txt = re.sub(r'(\n\s*){3,}', '\n\n  ', txt)
txt = "\n".join(line.rstrip() for line in txt.splitlines()) + "\n"

# The importer resolves named materials in declaration order. Promote inline
# definitions before their first reference to avoid transparent placeholder
# materials (notably Kuka/Allegro's Grey).
root = ET.fromstring(txt)
global_materials = {material.get("name") for material in root.findall("material")}
definitions = {}
for material in root.iter("material"):
    name = material.get("name")
    if name and name not in global_materials and len(material):
        definitions.setdefault(name, ET.tostring(material, encoding="unicode").strip())
if definitions:
    header = re.search(r"<robot\b[^>]*>", txt)
    txt = txt[:header.end()] + "\n  " + "\n  ".join(definitions.values()) + txt[header.end():]

with open(args.dst, "w") as f:
    f.write(txt)

n_links_after = len(re.findall(r"<link\s+name=", txt))
n_joints_after = len(re.findall(r"<joint\s+name=", txt))
print(f"Wrote {args.dst}")
print(f"  links:  {n_links_before} -> {n_links_after}  (removed {n_links_before - n_links_after})")
print(f"  joints: {n_joints_before} -> {n_joints_after}  (removed {n_joints_before - n_joints_after})")
