"""Drop face-less ``o`` objects from Wavefront OBJ visual meshes.

Some vendor OBJ exports carry collapsed leftover objects (``o New_object``:
a handful of coincident vertices, no faces). Isaac Sim's >= 6.0 URDF importer
fails to define a mesh for such an object ("invalid points: Empty array") and
drops every object after it in the same file, so a link whose OBJ starts with
one imports with no visual geometry at all. Removing the face-less objects
changes no rendered geometry: their vertices are referenced by no face.

Vertex indices in OBJ files are global to the file, so the vertices of a
removed object are kept (they stay unreferenced) and only the ``o`` line and
its face-less body's non-vertex lines go; faces of later objects keep their
indices.

    python scripts/strip_faceless_obj_objects.py [--apply] PATH [PATH ...]
    python scripts/strip_faceless_obj_objects.py [--apply] --scan DIR
"""

import argparse
import os
import sys
from collections.abc import Iterator


def _objects(lines: list[str]) -> Iterator[tuple[int, int, str]]:
    """Yield (start, end, name) line ranges of each ``o`` object; the header before the first ``o`` is skipped."""
    start, name = None, None
    for index, line in enumerate(lines):
        if line.startswith("o "):
            if start is not None:
                yield start, index, name
            start, name = index, line[2:].strip()
    if start is not None:
        yield start, len(lines), name


def strip_faceless(path: str, apply: bool) -> int:
    lines = open(path, encoding="utf-8", errors="surrogateescape").read().splitlines(keepends=True)
    faceless = []
    for start, end, name in _objects(lines):
        body = lines[start + 1 : end]
        if not any(line.startswith("f ") for line in body):
            faceless.append((start, end, name, sum(line.startswith("v ") for line in body)))
    if not faceless:
        return 0
    for start, end, name, n_vertices in faceless:
        print(f"  {path}: object {name!r} has {n_vertices} vertices and no faces")
    if apply:
        keep = []
        drop = {index for start, end, _, _ in faceless for index in range(start, end)}
        for index, line in enumerate(lines):
            # Vertices stay so later faces keep their global indices.
            if index in drop and not line.startswith(("v ", "vn ", "vt ")):
                continue
            keep.append(line)
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as out:
            out.writelines(keep)
        print(f"  rewrote {path}: removed {len(faceless)} face-less object(s), {len(lines) - len(keep)} lines")
    return len(faceless)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="OBJ files to check.")
    parser.add_argument("--scan", help="Check every .obj under this directory instead.")
    parser.add_argument("--apply", action="store_true", help="Rewrite the files (default: report only).")
    args = parser.parse_args()
    paths = list(args.paths)
    if args.scan:
        for root, _, files in os.walk(args.scan):
            paths += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(".obj")]
    if not paths:
        parser.error("no OBJ files given")
    total = sum(strip_faceless(path, args.apply) for path in paths)
    print(f"{total} face-less object(s) in {len(paths)} file(s){' rewritten' if args.apply and total else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
