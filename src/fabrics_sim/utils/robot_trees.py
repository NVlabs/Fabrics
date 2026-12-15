"""Asset trees pinned on Hugging Face, and the robot trees fabrics-sim reads.

A pin is ``hf://datasets/<org>/<repo>@<40-hex commit>/<folder>``: the commit fixes the bytes, so the
pin is the content identity. ``models/robot_trees.yaml`` maps each tree name to its pin.
``tree_dir`` fetches a pinned folder through Hugging Face's own cache, which locks, is shared across
processes and refuses an incomplete snapshot. The cache is trusted as written: a cached file is not
re-hashed, so ``hf cache verify <repo> --repo-type dataset --revision <commit>`` checks it against the Hub.
"""

import re
from pathlib import Path, PurePosixPath

import yaml
from huggingface_hub import snapshot_download

ROBOT_TREES = Path(__file__).parents[1] / "models" / "robot_trees.yaml"

_PIN = re.compile(
    r"hf://datasets/(?P<repo>[\w.-]+/[\w.-]+)@(?P<commit>[0-9a-f]{40})/(?P<folder>[\w.-]+(?:/[\w.-]+)*)"
)
_PIN_GRAMMAR = (
    "an asset pin must be hf://datasets/<org>/<repo>@<40-hex commit>/<folder>, the folder a relative "
    "path of letters, digits, '_', '.' and '-' without '.' or '..' segments; pin the full commit the "
    "upload returned, never a branch, tag or short revision"
)


def parse_pin(root: str) -> tuple[str, str, str]:
    """Split a pin into ``(repo_id, commit, folder)`` without touching the network.

    Raises:
        ValueError: If ``root`` is not ``hf://datasets/<org>/<repo>@<40-hex commit>/<folder>``: a
            branch, tag or short revision moves or is ambiguous, and the folder must be a plain
            relative path inside the dataset.
    """
    # A malformed value is never echoed: a URL can carry a credential in a query or user part.
    if not isinstance(root, str):
        raise ValueError(_PIN_GRAMMAR)
    match = _PIN.fullmatch(root)
    if match is None or any(part in (".", "..") for part in match["folder"].split("/")):
        raise ValueError(_PIN_GRAMMAR)
    return match["repo"], match["commit"], match["folder"]


_fetched: dict[str, Path] = {}


def tree_dir(root: str) -> Path:
    """Return the local directory holding the pinned folder, downloading what the cache lacks.

    The directory is memoized per process. A long-lived process outlives cache pruning
    (``hf cache rm``), so a memoized directory that is gone is fetched again.

    Raises:
        ValueError: If ``root`` is not a pin (``parse_pin``) or its folder holds no file at the commit.
    """
    directory = _fetched.get(root)
    if directory is None or not directory.is_dir():
        directory = _fetched[root] = _fetch_tree_dir(root)
    return directory


def clear_fetched_trees() -> None:
    """Forget every directory ``tree_dir`` memoized, as when ``snapshot_download`` is replaced."""
    _fetched.clear()


def _fetch_tree_dir(root: str) -> Path:
    repo_id, commit, folder = parse_pin(root)
    snapshot = snapshot_download(
        repo_id, repo_type="dataset", revision=commit, allow_patterns=f"{folder}/*"
    )
    directory = Path(snapshot) / PurePosixPath(folder)
    if not directory.is_dir() or not any(directory.iterdir()):
        raise ValueError(f"asset pin {root!r}: {folder} holds no file at commit {commit}")
    return directory


def robot_tree_pins(table: Path = ROBOT_TREES) -> dict[str, str]:
    """Read a tree table, ``{tree: pin}``.

    Raises:
        ValueError: If the table is empty or an entry is not a pin, naming the tree.
    """
    with open(table, encoding="utf-8") as stream:
        entries = yaml.safe_load(stream)
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{table}: expected a mapping of tree name to pin, got {entries!r}")
    for tree, root in entries.items():
        try:
            parse_pin(root)
        except ValueError as error:
            raise ValueError(f"{table}: {tree}: {error}") from None
    return entries


def robot_tree_root(tree: str) -> Path:
    """Return the local directory of a tree ``models/robot_trees.yaml`` pins.

    Raises:
        KeyError: If the table does not name ``tree``.
    """
    pins = robot_tree_pins()
    if tree not in pins:
        raise KeyError(f"{ROBOT_TREES} pins no tree named {tree!r}; it pins {sorted(pins)}")
    return tree_dir(pins[tree])
