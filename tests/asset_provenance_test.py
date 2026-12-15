"""Every pinned asset tree has a licence and attribution record.

`licenses/assets/PROVENANCE.json` records each separately fetched export by its pin, with exact
copies of its attribution, licence and notice files beside it. A pin's commit fixes every payload
file's bytes; these tests read no fetched tree, so they hold each record to a pinned root and each
retained copy to its recorded bytes. The pages a record cites are derived from its root.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import TypedDict

import yaml

REPO = Path(__file__).resolve().parents[1]
RECORDS = REPO / "licenses/assets"
PROVENANCE = RECORDS / "PROVENANCE.json"
HF_ROOT = re.compile(r"hf://(?P<repo>[^@]+)@(?P<revision>[0-9a-f]{40})/(?P<tree>.+)")


class RetainedNotice(TypedDict):
    path: str
    size: int
    sha256: str
    source: str
    retained_copy: str


class Export(TypedDict):
    root: str
    provenance_record: str
    retained_notices: list[RetainedNotice]


def _exports() -> list[Export]:
    provenance = json.loads(PROVENANCE.read_text())
    assert provenance["schema_version"] == 2
    return provenance["exports"]


def _pins() -> dict[str, str]:
    return yaml.safe_load((REPO / "src/fabrics_sim/models/robot_trees.yaml").read_text())


def test_every_pin_is_recorded() -> None:
    roots = [export["root"] for export in _exports()]
    recorded = set(roots)
    pinned = set(_pins().values())

    assert len(roots) == len(recorded), "two records for one root"
    assert sorted(pinned - recorded) == [], "a pin with no record"
    assert sorted(recorded - pinned) == [], "a record for a root the repo does not pin"


def test_records_cite_their_own_revision() -> None:
    # Cited pages are derived from the root, so a re-pin cannot leave them naming the old revision.
    for export in _exports():
        root = HF_ROOT.fullmatch(export["root"])
        assert root, f"{export['root']} is not an hf:// export at a commit revision"
        page = f"https://huggingface.co/{root['repo']}/blob/{root['revision']}/{root['tree']}"
        assert export["provenance_record"] == f"{page}/ATTRIBUTION.md", export["root"]
        for notice in export["retained_notices"]:
            assert notice["path"] == Path(notice["retained_copy"]).name, notice["retained_copy"]
            assert notice["source"] == f"{page}/{notice['path']}", notice["retained_copy"]


def test_retained_copies_are_the_recorded_bytes() -> None:
    # Recorded names are compared as relative strings, so an absolute or unnormalised retained_copy
    # cannot match a file in the tree.
    files = {path.relative_to(RECORDS).as_posix() for path in RECORDS.rglob("*") if path.is_file()}
    copies: set[str] = set()
    for export in _exports():
        assert export["retained_notices"], f"no legal files for {export['root']}"
        for notice in export["retained_notices"]:
            name = notice["retained_copy"]
            assert name in files, f"{name} is not a file under {RECORDS}"
            assert name not in copies, f"{name} retained by two records"
            copies.add(name)
            data = (RECORDS / name).read_bytes()
            assert len(data) == notice["size"], name
            assert hashlib.sha256(data).hexdigest() == notice["sha256"], name

    assert sorted(files - copies - {PROVENANCE.name}) == [], "a file no record retains"
