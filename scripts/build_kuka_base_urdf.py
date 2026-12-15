"""Prepare physical Kuka/Allegro links and define its missing orange material."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

from fabrics_sim.utils.path_utils import writable_models_directory

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    urdf_dir = parser.parse_args().models_dir / "urdf/kuka_allegro"
    output = urdf_dir / "kuka_allegro_no_spheres.urdf"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/strip_collision_spheres.py"),
            "--in",
            str(urdf_dir / "kuka_allegro.urdf"),
            "--out",
            str(output),
        ],
        check=True,
    )
    # The source references Gazebo/Orange but ships no URDF color definition.
    # An explicit opaque color prevents the importer creating transparent STL
    # shells. Keep this appearance correction out of the runtime renderer.
    text = output.read_text()
    header = re.search(r"<robot\b[^>]*>", text)
    material = '\n  <material name="Orange"><color rgba="1 0.5 0 1"/></material>'
    output.write_text(text[: header.end()] + material + text[header.end() :])


if __name__ == "__main__":
    main()
