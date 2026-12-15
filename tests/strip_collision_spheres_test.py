"""URDF preparation retains visible materials and removes fabric-only bodies."""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def test_prepared_urdf_declares_materials_before_references(tmp_path: Path) -> None:
    source = tmp_path / "source.urdf"
    output = tmp_path / "base.urdf"
    source.write_text("""<robot name="probe">
      <link name="base"><visual><material name="Grey"/></visual></link>
      <link name="hand"><visual><material name="Grey"><color rgba="0.2 0.2 0.2 1"/></material></visual></link>
      <link name="r_palm_ctrl"/>
      <joint name="r_palm_ctrl_joint" type="fixed"><parent link="hand"/><child link="r_palm_ctrl"/></joint>
    </robot>""")
    script = Path(__file__).resolve().parents[1] / "scripts/strip_collision_spheres.py"
    subprocess.run(
        [sys.executable, str(script), "--in", str(source), "--out", str(output)], check=True
    )
    robot = ET.parse(output).getroot()
    assert robot[0].tag == "material"
    assert robot[0].find("color").get("rgba") == "0.2 0.2 0.2 1"
    assert [link.get("name") for link in robot.findall("link")] == ["base", "hand"]
    assert not robot.findall("joint")
