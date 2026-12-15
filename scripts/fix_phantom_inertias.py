# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Patch fictitious URDF link inertias to negligible values.

A robot URDF (Franka, droid, kuka_allegro, ...) can have
sphere FK frames + control-point frames + alignment links that exist
only for kinematics and have no physical mass. They were given the
URDF importer's default `mass=1.0 kg, I_diag=[1, 1, 1] kg·m²` — a
massive non-physical contribution that corrupts any inertial summation.

This script identifies those links by name pattern and rewrites their
inertial block to `mass=1e-9 kg, I=1e-12 kg·m² · I_3`. Newton/PhysX
still gets non-zero values (avoids singular mass matrix) but the
contribution to total inertia is negligible (`1e-9 · 268 ≈ 3e-7 kg`).

Usage:
    # dry run — print what would change, don't modify files
    python scripts/fix_phantom_inertias.py --urdf <path>

    # apply in-place
    python scripts/fix_phantom_inertias.py --urdf <path> --apply
"""

import argparse
import re
import shutil
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


_FICT_PATTERNS = [
    r"_sphere\d*$",
    r"_ctrl(_[xyz][pn])?$",
    r"_align_link$",
    r"_pp$|_mp$|_dp$",
    r"_pt$",
    # Mount/alignment frames added later (after a physics USD surfaced
    # them as "negative mass / invalid inertia" warnings in PhysX). These
    # have zero-mass/zero-inertia inertial blocks in the source URDF, which
    # PhysX treats as invalid and falls back to mass=1, I={1,1,1} —
    # corrupting the floating-base dynamics.
    r"_mount_link$",
    r"_end_effector_mount_link$",
]
_FICT_RE = re.compile("|".join(_FICT_PATTERNS))

# Target inertial values for fictitious links.
PHANTOM_MASS = 1e-9
PHANTOM_INERTIA = 1e-12  # diagonal entry


def is_fictitious(name):
    return bool(_FICT_RE.search(name))


def is_already_phantom(inertial_el, mass_thresh=1e-6, inertia_thresh=1e-9):
    """Return True if the inertial block already has phantom-level values.

    "Phantom" means small but STRICTLY POSITIVE. A zero-mass/zero-inertia
    block is NOT phantom — PhysX treats it as invalid and substitutes
    mass=1 kg, I={1,1,1} — which is precisely what we're trying to prevent.
    So the check requires `0 < m <= mass_thresh` and at least one inertia
    diagonal `0 < v <= inertia_thresh`.
    """
    mass_el = inertial_el.find("mass")
    if mass_el is None:
        return False
    try:
        m = float(mass_el.get("value", "0"))
    except ValueError:
        return False
    if m <= 0 or m > mass_thresh:
        return False
    inertia_el = inertial_el.find("inertia")
    if inertia_el is None:
        return False
    saw_positive_diag = False
    for k in ("ixx", "iyy", "izz"):
        try:
            v = float(inertia_el.get(k, "0"))
        except ValueError:
            return False
        if v < 0 or v > inertia_thresh:
            return False
        if v > 0:
            saw_positive_diag = True
    return saw_positive_diag


def _build_phantom_inertial():
    """Return a fresh <inertial> element with phantom values."""
    inertial = ET.Element("inertial")
    ET.SubElement(inertial, "origin", attrib={"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", attrib={"value": str(PHANTOM_MASS)})
    ET.SubElement(inertial, "inertia", attrib={
        "ixx": str(PHANTOM_INERTIA), "iyy": str(PHANTOM_INERTIA), "izz": str(PHANTOM_INERTIA),
        "ixy": "0", "ixz": "0", "iyz": "0",
    })
    return inertial


def patch_link(link_el, dry_run):
    """Patch a single <link> element's inertial block. Returns
    (action, old_mass, old_inertia_diag). action is one of:
      "patched_existing" — overwrote <inertial>
      "added"            — no <inertial> existed; appended phantom block
      None               — already at phantom values, no change
    """
    inertial = link_el.find("inertial")

    # Case 1: no inertial tag — the URDF importer (newton) injects default
    # mass=1.0, I=1.0·I_3 which is the bulk of the phantom-mass problem on
    # sphere FK frames. Add an explicit phantom block.
    if inertial is None:
        if not dry_run:
            link_el.append(_build_phantom_inertial())
        return ("added", None, None)

    if is_already_phantom(inertial):
        return None

    # Case 2: inertial declared with non-phantom values — overwrite.
    old_mass_el = inertial.find("mass")
    old_inertia_el = inertial.find("inertia")
    old_mass = float(old_mass_el.get("value")) if old_mass_el is not None else None
    if old_inertia_el is not None:
        old_diag = tuple(float(old_inertia_el.get(k, "0")) for k in ("ixx", "iyy", "izz"))
    else:
        old_diag = None

    if not dry_run:
        if old_mass_el is not None:
            old_mass_el.set("value", str(PHANTOM_MASS))
        else:
            ET.SubElement(inertial, "mass", attrib={"value": str(PHANTOM_MASS)})
        if old_inertia_el is not None:
            for k in ("ixx", "iyy", "izz"):
                old_inertia_el.set(k, str(PHANTOM_INERTIA))
            for k in ("ixy", "ixz", "iyz"):
                old_inertia_el.set(k, "0")
        else:
            ET.SubElement(inertial, "inertia", attrib={
                "ixx": str(PHANTOM_INERTIA), "iyy": str(PHANTOM_INERTIA), "izz": str(PHANTOM_INERTIA),
                "ixy": "0", "ixz": "0", "iyz": "0",
            })

    return ("patched_existing", old_mass, old_diag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True, help="Path to URDF to patch")
    ap.add_argument("--apply", action="store_true",
                    help="Write the patched URDF in-place (default: dry-run "
                         "only — print summary and exit without modifying).")
    ap.add_argument("--backup-suffix", default=".bak",
                    help="If applying, save original to <urdf>.<suffix>")
    args = ap.parse_args()

    urdf_path = Path(args.urdf).resolve()
    if not urdf_path.is_file():
        print(f"URDF not found: {urdf_path}")
        sys.exit(1)

    tree = ET.parse(str(urdf_path))
    root = tree.getroot()

    patched_existing = []   # (name, old_mass, old_diag)
    added = []              # name (no inertial in URDF -> newton default 1 kg)
    skipped_real = []
    skipped_already_phantom = []

    for link in root.findall("link"):
        name = link.get("name", "")
        if not is_fictitious(name):
            skipped_real.append(name)
            continue
        info = patch_link(link, dry_run=not args.apply)
        if info is None:
            skipped_already_phantom.append(name)
        elif info[0] == "patched_existing":
            patched_existing.append((name, info[1], info[2]))
        elif info[0] == "added":
            added.append(name)

    print(f"\n=== {urdf_path} ===")
    print(f"  fictitious links found:        "
          f"{len(patched_existing) + len(added) + len(skipped_already_phantom)}")
    print(f"  patched existing <inertial>:   {len(patched_existing)}")
    print(f"  added phantom <inertial>:      {len(added)}    "
          f"(was relying on newton importer default = 1.0 kg)")
    print(f"  already phantom (skipped):     {len(skipped_already_phantom)}")
    print(f"  real links (skipped):          {len(skipped_real)}")

    if patched_existing:
        print(f"\n  Patches to existing <inertial> blocks (first 10):")
        for name, m, diag in patched_existing[:10]:
            diag_str = f"[{diag[0]:.2e}, {diag[1]:.2e}, {diag[2]:.2e}]" if diag else "(none)"
            print(f"    {name:<55s}  m={m}  I_diag={diag_str}")

    if added:
        print(f"\n  Adding <inertial> to {len(added)} links (first 10):")
        for name in added[:10]:
            print(f"    {name}")

    masses_to_remove = sum(m for _, m, _ in patched_existing if m is not None)
    estimated_phantom_removed = masses_to_remove + 1.0 * len(added)
    print(f"\n  Estimated phantom mass eliminated: "
          f"{estimated_phantom_removed:.4f} kg")
    print(f"    {masses_to_remove:.4f} kg from existing-block patches")
    print(f"    {1.0 * len(added):.4f} kg from newton-default elimination "
          f"(1 kg/link × {len(added)} links)")

    n_changes = len(patched_existing) + len(added)
    if args.apply and n_changes:
        backup_path = urdf_path.with_suffix(urdf_path.suffix + args.backup_suffix)
        shutil.copy2(urdf_path, backup_path)
        tree.write(str(urdf_path), xml_declaration=True, encoding="utf-8")
        print(f"\n  WROTE patched URDF in-place. Original saved to:")
        print(f"    {backup_path}")
    elif not args.apply:
        print(f"\n  DRY RUN — no files modified. Re-run with --apply to write.")


if __name__ == "__main__":
    main()
