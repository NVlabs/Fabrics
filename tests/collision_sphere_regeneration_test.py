"""A full sphere regeneration keeps the spheres a config declares as authored."""

import xml.etree.ElementTree as ET
from argparse import Namespace
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
import yaml
from pxr import Usd

from fabrics_sim.utils.robot_trees import robot_tree_root
from fabrics_sim.utils.usd_collision_spheres import read_collision_spheres
from scripts import generate_collision_spheres as generator

Sphere = tuple[np.ndarray, float]


class SphereConfig(TypedDict):
    center: list[float]
    radius: float


class AuthoredLink(TypedDict):
    name: str
    spheres: list[SphereConfig]


class AuthoredGroup(TypedDict):
    name: str
    links: list[AuthoredLink]


class SourceConfig(TypedDict, total=False):
    source_urdf: str


class AuthoredConfig(SourceConfig):
    output_urdf: str
    collision_spheres_usd: str
    groups: list[AuthoredGroup]


def published_spheres(robot_dir: Path, usd_path: Path) -> dict[str, list[Sphere]]:
    """The published spheres per parent link, in the published order."""
    radii = read_collision_spheres(Usd.Stage.Open(str(usd_path)))
    spheres: dict[str, list[Sphere]] = {}
    for joint in ET.parse(robot_dir / "rizon4s_collision_spheres.urdf").getroot().iter("joint"):
        child = joint.find("child").get("link")
        center = np.array([float(x) for x in joint.find("origin").get("xyz").split()])
        spheres.setdefault(joint.find("parent").get("link"), []).append((center, radii[child]))
    return spheres


@pytest.fixture
def published() -> tuple[Path, Path]:
    files = robot_tree_root("rizon4s_sharpa")
    return files / "urdf" / "rizon4s_sharpa", files / "collision_spheres" / "rizon4s_sharpa.usda"


def test_regeneration_keeps_authored_adapter_spheres(
    published: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    robot_dir, usd_path = published
    expected = published_spheres(robot_dir, usd_path)
    models = tmp_path / "urdf" / "rizon4s_sharpa"
    models.mkdir(parents=True)
    # Only the mesh inputs are linked: every output the config names is written fresh here.
    for mesh_dir in ("meshes", "right_sharpa_wave"):
        (models / mesh_dir).symlink_to(robot_dir / mesh_dir, target_is_directory=True)
    (tmp_path / "collision_spheres").mkdir()

    # The adapter's ring sphere is hand-kept from an earlier fit, so no fit reproduces it: the
    # config declares both adapter spheres instead of the adapter mesh.
    config = yaml.safe_load((robot_dir / "sphere_gen_config.yaml").read_text())
    (models / "robot.urdf").symlink_to(robot_dir / "rizon4s_sharpa_no_spheres.urdf")
    config["source_urdf"] = "robot.urdf"
    adapter = next(group for group in config["groups"] if group["name"] == "adapter")
    adapter["links"] = [
        {
            "name": "adapter_link",
            "spheres": [
                {"center": center.tolist(), "radius": radius}
                for center, radius in expected["adapter_link"]
            ],
        }
    ]
    # The housing-free asset keeps its numeric camera surrogate without a mesh fitting group.
    config["groups"].append(
        {
            "name": "camera",
            "links": [
                {
                    "name": "wrist_camera_optical_frame",
                    "spheres": [
                        {"center": center.tolist(), "radius": radius}
                        for center, radius in expected["wrist_camera_optical_frame"]
                    ],
                }
            ],
        }
    )
    config_path = models / "sphere_gen_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    # The CMA-ES fit is replaced by the published fit of each mesh link, in config order.
    fits = [
        expected[link["name"]]
        for group in config["groups"]
        for link in group["links"]
        if "mesh" in link
    ]
    monkeypatch.setattr(generator, "run_sphere_gen_subprocess", lambda *_: fits.pop(0))
    monkeypatch.setattr(generator, "compute_bbox_diagonal", lambda _: 0.1)

    generator.run_generate(
        Namespace(
            config=str(config_path), models_dir=models, dry_run=False, groups=None, no_xacro=True
        )
    )

    assert fits == []
    regenerated_usd = tmp_path / "collision_spheres" / "rizon4s_sharpa.usda"
    regenerated = published_spheres(models, regenerated_usd)
    assert sum(len(spheres) for spheres in regenerated.values()) == 64
    assert list(regenerated) == list(expected)
    for link, spheres in expected.items():
        assert [radius for _, radius in regenerated[link]] == [radius for _, radius in spheres]
        np.testing.assert_array_equal(
            [center for center, _ in regenerated[link]], [center for center, _ in spheres]
        )
    assert list(read_collision_spheres(Usd.Stage.Open(str(regenerated_usd)))) == list(
        read_collision_spheres(Usd.Stage.Open(str(usd_path)))
    )


@pytest.mark.parametrize(
    ("link", "message"),
    [
        (
            {"name": "l", "mesh": "m.stl", "spheres": [{"center": [0, 0, 0], "radius": 0.01}]},
            "both a mesh to fit and authored spheres",
        ),
        ({"name": "l", "spheres": []}, "nonempty list"),
        ({"name": "l", "spheres": [{"center": [0, 0], "radius": 0.01}]}, "3 finite numbers"),
        ({"name": "l", "spheres": [{"center": [0, 0, "nan"], "radius": 0.01}]}, "3 finite"),
        ({"name": "l", "spheres": [{"center": [0, 0, 0], "radius": 0.0}]}, "radius must be"),
        ({"name": "l", "spheres": [{"center": [0, 0, 0], "radius": True}]}, "radius must be"),
        ({"name": "l", "spheres": [{"center": [0, 0, 0], "radius": None}]}, "radius must be"),
        ({"name": "l", "spheres": [{"center": [0, True, 0], "radius": 0.01}]}, "3 finite"),
        (
            {"name": "l", "spheres": [{"center": [0, 0, 0]}]},
            r"sphere 1: needs exactly the keys center and radius, got \['center'\]$",
        ),
        (
            {"name": "l", "spheres": [{"center": [0, 0, 0], "radius": 0.01, "r": 1}]},
            r"got \['center', 'r', 'radius'\]$",
        ),
        ({"name": "l", "spheres": [[0, 0, 0, 0.01]]}, r"sphere 1: .* got a list of 4$"),
    ],
)
def test_invalid_authored_spheres_are_refused(link: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generator.authored_spheres(link)


@pytest.mark.parametrize(
    ("sphere_yaml", "message"),
    [
        ("{center: [0, 0, 0], radius: 1e-3}", r"radius .* got '1e-3'.* write 1\.0e-3"),
        ("{center: [0, 0, 1e-3], radius: 0.01}", r"center .* got '1e-3'.* write 1\.0e-3"),
    ],
)
def test_an_exponent_yaml_reads_as_text_is_refused_with_its_spelling(
    sphere_yaml: str, message: str
) -> None:
    link = {"name": "l", "spheres": [yaml.safe_load(sphere_yaml)]}
    with pytest.raises(ValueError, match=message):
        generator.authored_spheres(link)


def test_an_exponent_with_a_dot_is_a_number() -> None:
    link = {"name": "l", "spheres": [yaml.safe_load("{center: [0, 0, 1.0e-3], radius: 1.0e-3}")]}
    [(center, radius)] = generator.authored_spheres(link)
    assert center.tolist() == [0.0, 0.0, 0.001]
    assert radius == 0.001


def test_a_link_declared_twice_is_refused(tmp_path: Path) -> None:
    sphere = {"center": [0.0, 0.0, 0.0], "radius": 0.01}
    config_path = tmp_path / "config.yaml"
    (tmp_path / "robot.urdf").write_text('<robot name="r"><link name="l"/></robot>')
    config_path.write_text(
        yaml.safe_dump(
            {
                "source_urdf": "robot.urdf",
                "groups": [
                    {"name": "a", "links": [{"name": "l", "spheres": [sphere]}]},
                    {"name": "b", "links": [{"name": "l", "spheres": [sphere]}]},
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="'l' appears twice"):
        generator.run_generate(
            Namespace(
                config=str(config_path),
                models_dir=tmp_path,
                dry_run=True,
                groups=None,
                no_xacro=True,
            )
        )


@pytest.fixture
def authored_config(tmp_path: Path) -> AuthoredConfig:
    (tmp_path / "robot.urdf").write_text('<robot name="r"><link name="adapter"/></robot>')
    return {
        "source_urdf": "robot.urdf",
        "output_urdf": "spheres.urdf",
        "collision_spheres_usd": "spheres.usda",
        "groups": [
            {
                "name": "authored",
                "links": [
                    {
                        "name": "adapter",
                        "spheres": [
                            {"center": [0.123456789, -0.000012345, 0.0], "radius": 0.0123456789}
                        ],
                    }
                ],
            }
        ],
    }


def generate_config(tmp_path: Path, config: AuthoredConfig) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    generator.run_generate(
        Namespace(
            config=str(config_path),
            models_dir=tmp_path,
            dry_run=False,
            groups=None,
            no_xacro=True,
        )
    )


@pytest.mark.parametrize("radius", [0.0123456789, 0.00001])
def test_authored_values_survive_both_writers(
    tmp_path: Path,
    authored_config: AuthoredConfig,
    radius: float,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sphere = authored_config["groups"][0]["links"][0]["spheres"][0]
    sphere["radius"] = radius
    generate_config(tmp_path, authored_config)
    joint = ET.parse(tmp_path / "spheres.urdf").getroot().find("joint")
    assert [float(x) for x in joint.find("origin").get("xyz").split()] == sphere["center"]
    assert read_collision_spheres(Usd.Stage.Open(str(tmp_path / "spheres.usda"))) == {
        "adapter_sphere1": radius,
    }
    printed = capsys.readouterr().out.split("collision_sphere_radii:\n", 1)[1].splitlines()[0]
    assert yaml.safe_load(printed) == [radius]


@pytest.mark.parametrize(
    "invalid",
    [
        "missing_source",
        "absolute_source",
        "output_is_source",
        "output_hardlinks_source",
        "unknown_parent",
        "link_clash",
        "joint_clash",
        "usd_frame",
        "radius",
        "fitted_link_clash",
        "fitted_joint_clash",
        "fitted_usd_frame",
        "fitted_clash_selected",
        "fitted_clash_mesh_only",
    ],
)
def test_config_is_validated_before_fitting_or_outputs_change(
    tmp_path: Path,
    authored_config: AuthoredConfig,
    invalid: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted_link = "arm"
    selected_groups = None
    if invalid == "missing_source":
        del authored_config["source_urdf"]
        message = "source_urdf"
    elif invalid == "absolute_source":
        authored_config["source_urdf"] = str(tmp_path / "robot.urdf")
        message = "source_urdf must be relative to --models-dir"
    elif invalid == "output_is_source":
        authored_config["output_urdf"] = "./robot.urdf"
        message = "output_urdf .* would overwrite source_urdf"
    elif invalid == "output_hardlinks_source":
        (tmp_path / "spheres.urdf").hardlink_to(tmp_path / "robot.urdf")
        message = "output_urdf .* would overwrite source_urdf"
    elif invalid == "unknown_parent":
        authored_config["groups"][0]["links"][0]["name"] = "typo"
        message = "unknown.*typo"
    elif invalid == "link_clash":
        (tmp_path / "robot.urdf").write_text(
            '<robot name="r"><link name="adapter"/><link name="adapter_sphere1"/></robot>'
        )
        message = "adapter_sphere1.*already exists"
    elif invalid == "joint_clash":
        (tmp_path / "robot.urdf").write_text(
            '<robot name="r"><link name="adapter"/>'
            '<joint name="adapter_joint_sphere1" type="fixed"/></robot>'
        )
        message = "adapter_joint_sphere1.*already exists"
    elif invalid == "usd_frame":
        (tmp_path / "robot.urdf").write_text('<robot name="r"><link name="arm-link"/></robot>')
        authored_config["groups"][0]["links"][0]["name"] = "arm-link"
        message = "Invalid collision sphere frame for USD"
    elif invalid == "radius":
        authored_config["groups"][0]["links"][0]["spheres"][0]["radius"] = -1.0
        message = "radius must be a positive number"
    elif invalid in ("fitted_link_clash", "fitted_clash_selected", "fitted_clash_mesh_only"):
        # The fit has not run yet, so any sphere index up to the group's max_spheres may clash.
        (tmp_path / "robot.urdf").write_text(
            '<robot name="r"><link name="adapter"/><link name="arm_sphere3"/></robot>'
        )
        message = "arm_sphere3.*already exists.* without generated sphere links"
        if invalid == "fitted_clash_selected":
            selected_groups = ["fitted"]
        elif invalid == "fitted_clash_mesh_only":
            authored_config["groups"] = []
    elif invalid == "fitted_joint_clash":
        (tmp_path / "robot.urdf").write_text(
            '<robot name="r"><link name="adapter"/>'
            '<joint name="arm_joint_sphere2" type="fixed"/></robot>'
        )
        message = "arm_joint_sphere2.*already exists"
    elif invalid == "fitted_usd_frame":
        fitted_link = "arm-link"
        message = "Invalid collision sphere frame for USD"
    else:
        raise AssertionError(invalid)
    (tmp_path / "mesh.stl").touch()
    source_text = (tmp_path / "robot.urdf").read_text()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                **authored_config,
                "groups": [
                    {"name": "fitted", "links": [{"name": fitted_link, "mesh": "mesh.stl"}]},
                    *authored_config["groups"],
                ],
            }
        )
    )
    fits: list[str] = []

    def fit(
        mesh_path: str, min_s: int, max_s: int, padding: float, defaults: dict[str, float]
    ) -> list[Sphere]:
        fits.append(mesh_path)
        return [(np.zeros(3), 0.01)]

    monkeypatch.setattr(generator, "run_sphere_gen_subprocess", fit)
    outputs = [tmp_path / "spheres.urdf", tmp_path / "spheres.usda"]
    if invalid == "output_hardlinks_source":
        outputs = outputs[1:]
    for output in outputs:
        output.write_text("existing output\n")
    with pytest.raises(ValueError, match=message):
        generator.run_generate(
            Namespace(
                config=str(config_path),
                models_dir=tmp_path,
                dry_run=False,
                groups=selected_groups,
                no_xacro=True,
            )
        )
    assert fits == []
    assert [output.read_text() for output in outputs] == ["existing output\n"] * len(outputs)
    assert (tmp_path / "robot.urdf").read_text() == source_text


def test_printed_radii_stay_on_one_line(capsys: pytest.CaptureFixture[str]) -> None:
    radii = [0.0123 + i * 0.001 for i in range(20)]
    generator.print_yaml_config([f"link_sphere{i + 1}" for i in range(20)], radii)
    printed = capsys.readouterr().out.split("collision_sphere_radii:\n", 1)[1].splitlines()[0]
    assert yaml.safe_load(printed) == radii


@pytest.mark.parametrize("selected_groups", [None, ["fitted"]])
def test_mesh_only_config_keeps_fitted_precision_without_source_urdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selected_groups: list[str] | None,
) -> None:
    (tmp_path / "mesh.stl").touch()
    config_path = tmp_path / "config.yaml"
    groups = [{"name": "fitted", "links": [{"name": "arm", "mesh": "mesh.stl"}]}]
    if selected_groups is not None:
        groups.append({"name": "excluded", "links": [{"name": "bad", "spheres": []}]})
    config_path.write_text(
        yaml.safe_dump(
            {
                "output_urdf": "spheres.urdf",
                "collision_spheres_usd": "spheres.usda",
                "groups": groups,
            }
        )
    )
    monkeypatch.setattr(
        generator,
        "run_sphere_gen_subprocess",
        lambda *_: [
            (np.array([0.123456, 0.0, 0.0]), 0.012345),
        ],
    )
    generator.run_generate(
        Namespace(
            config=str(config_path),
            models_dir=tmp_path,
            dry_run=False,
            groups=selected_groups,
            no_xacro=True,
        )
    )
    joint = ET.parse(tmp_path / "spheres.urdf").getroot().find("joint")
    assert joint.find("origin").get("xyz") == "0.1235 0.0000 0.0000"
    assert read_collision_spheres(Usd.Stage.Open(str(tmp_path / "spheres.usda"))) == {
        "arm_sphere1": 0.0123,
    }
