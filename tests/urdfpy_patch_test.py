"""Postinstall must support runtime-only and optional asset-authoring installs."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("installed", [False, True])
def test_optional_urdfpy_postinstall(tmp_path: Path, installed: bool) -> None:
    site = tmp_path / "site"
    sources = {
        "networkx/classes/graph.py": "from collections import Mapping\n",
        "networkx/classes/coreviews.py": "from collections import Mapping\n",
        "networkx/classes/reportviews.py": "from collections import Mapping, Set, Iterable\n",
        "networkx/algorithms/dag.py": "from fractions import gcd\n",
        "networkx/algorithms/lowest_common_ancestors.py": "from collections import defaultdict, Mapping, Set\n",
        "networkx/readwrite/graphml.py": '(np.int, "int"), (np.int8, "int"),\n',
    }
    if installed:
        sources.update({"urdfpy/urdf.py": "x.astype(np.float)\n", "urdfpy/utils.py": "x.astype(np.float)\n"})
    for name, source in sources.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    pip = tmp_path / "pip"
    pip.write_text(
        '#!/bin/bash\n'
        + ('if [ "$2" = urdfpy ]; then exit 1; fi\n' if not installed else '')
        + f'echo "Location: {site}"\n'
    )
    pip.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    script = Path(__file__).resolve().parents[1] / "urdfpy_patch.sh"
    for _ in range(2):  # Applying the patch twice is harmless.
        result = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr
    if installed:
        assert (site / "urdfpy/urdf.py").read_text() == "x.astype(float)\n"
        assert (site / "urdfpy/utils.py").read_text() == "x.astype(float)\n"
        assert (site / "networkx/algorithms/dag.py").read_text() == "from math import gcd\n"
    else:
        assert "skipping" in result.stdout
        for name, source in sources.items():
            assert (site / name).read_text() == source
