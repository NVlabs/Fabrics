"""Validate CAD selection before the wrist generator enters FreeCAD geometry."""

import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_rizon4s_wrist_meshes.py"


@pytest.fixture(scope="module")
def bound_module_robot_trees() -> None:
    """CLI validation needs no published robot assets during module setup."""


@pytest.fixture
def bound_robot_trees() -> None:
    """CLI cases use only temporary paths, so do not fetch or bind robot assets."""


class Matrix:
    def scale(self, x: float, y: float, z: float) -> None:
        pass


@dataclass
class Document:
    FileName: str

    def recompute(self) -> None:
        pass

    def getObject(self, name: str) -> None:
        return None


@pytest.fixture(autouse=True)
def freecad_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    # freecadcmd runs main at file execution; exercise that CLI boundary without
    # requiring FreeCAD or entering geometry generation.
    monkeypatch.setitem(
        sys.modules,
        "FreeCAD",
        SimpleNamespace(Matrix=Matrix, Document=Document, openDocument=Document),
    )
    monkeypatch.setitem(sys.modules, "Mesh", SimpleNamespace(Mesh=object))
    monkeypatch.setitem(sys.modules, "MeshPart", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "Part", SimpleNamespace(Shape=object, Solid=object))


@pytest.mark.parametrize("kind", ["omitted", "missing", "directory", "wrong_extension"])
def test_invalid_cad_fails_at_argument_parsing(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cad = tmp_path / "adapter.FCStd"
    if kind == "directory":
        cad.mkdir()
    elif kind == "wrong_extension":
        cad = tmp_path / "adapter.step"
        cad.touch()
    argv = [str(SCRIPT), "--models-dir", str(tmp_path)]
    if kind != "omitted":
        argv += ["--cad", str(cad)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT))
    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "--cad" in diagnostic
    assert "unrecognized arguments" not in diagnostic
    if kind == "omitted":
        assert "required" in diagnostic
    elif kind == "wrong_extension":
        assert "must be a FreeCAD .FCStd document" in diagnostic
    else:
        assert "document not found" in diagnostic


def test_missing_body_error_identifies_the_selected_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cad = tmp_path / "selected.FCStd"
    cad.touch()
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--models-dir", str(tmp_path), "--cad", str(cad)]
    )
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT))
    assert error.value.code == 1
    assert f"{cad} has no object 'Body001'" in capsys.readouterr().err
