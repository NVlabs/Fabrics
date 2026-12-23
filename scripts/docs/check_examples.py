#!/usr/bin/env python3
"""Check the commands in the README and manual against the repository, without running them.

For every `python …` / `freecadcmd …` line in a bash fence it checks that the script and any
repository path the line names exist, that each option is declared by that script's argument
parser (read from its source, per subcommand) or by the launcher it delegates to, and that a
`--robot` given to an example names a packaged robot config. It checks option names, not
their values or behavior: nothing is imported or executed.
"""

from __future__ import annotations

import ast
import re
import shlex
from pathlib import Path

from build_site import MANUAL, ROOT

ROBOT_CONFIGS = ROOT / "src/fabrics_sim/robot_configs"
LAUNCHER = ROOT / "src/fabrics_sim/utils/isaaclab_launcher.py"
REPOSITORY_DIRECTORIES = ("examples/", "scripts/", "tests/", "docs/", "src/")
ENVIRONMENT_ASSIGNMENT = re.compile(r"^[A-Z_][A-Z0-9_]*=")

# Options `isaaclab.app.add_launcher_args` declares at the Isaac Lab revision setup.py pins
# (source/isaaclab_isaacsim/isaaclab_isaacsim/app/kit_launcher.py, KitLauncher.add_launcher_args).
# The docs build cannot import Isaac Lab, so the list is recorded with the revision it was
# read from; a different pin fails until the list is read again from that revision.
ISAACLAB_REVISION = "ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278"
ISAACLAB_LAUNCHER_OPTIONS = frozenset(
    {
        "--livestream",
        "--xr",
        "--device",
        "--visualizer",
        "--viz",
        "--verbose",
        "--info",
        "--experience",
        "--deterministic",
        "--kit_args",
        "--anim_recording_enabled",
        "--anim_recording_start_time",
        "--anim_recording_stop_time",
        "--max_visible_envs",
    }
)


def pinned_isaaclab_revision() -> str:
    """Read `ISAACLAB_REVISION` from setup.py without executing it."""
    for node in ast.parse((ROOT / "setup.py").read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and [target.id for target in node.targets if isinstance(target, ast.Name)]
            == ["ISAACLAB_REVISION"]
            and isinstance(node.value, ast.Constant)
        ):
            return node.value.value
    raise ValueError("setup.py does not assign ISAACLAB_REVISION")


def _option_names(call: ast.Call) -> list[str]:
    names = [arg.value for arg in call.args if isinstance(arg, ast.Constant)]
    options = [name for name in names if isinstance(name, str) and name.startswith("-")]
    for keyword in call.keywords:
        action = keyword.value
        if (
            keyword.arg == "action"
            and isinstance(action, ast.Attribute)
            and action.attr == "BooleanOptionalAction"
        ):
            options += [
                "--no-" + name.removeprefix("--") for name in options if name.startswith("--")
            ]
    return options


def declared_options(script: Path) -> tuple[set[str], dict[str, set[str]], bool]:
    """Options a script's parsers declare, read from its source.

    Returns:
        The options of the top-level parser (and its argument groups), the options of each
        subcommand by name, and whether the script adds the Isaac Lab launcher options.
    """
    tree = ast.parse(script.read_text(), filename=str(script))
    subcommand_of: dict[str, str] = {}
    calls: list[ast.Call] = []
    delegates = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            function = node.value.func
            if (
                isinstance(function, ast.Attribute)
                and function.attr == "add_parser"
                and node.value.args
                and isinstance(node.value.args[0], ast.Constant)
            ):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        subcommand_of[target.id] = node.value.args[0].value
        if isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Name) and function.id == "add_fabrics_isaaclab_args":
                delegates = True
            elif isinstance(function, ast.Attribute) and function.attr == "add_argument":
                calls.append(node)
    common: set[str] = set()
    subcommands: dict[str, set[str]] = {name: set() for name in subcommand_of.values()}
    for call in calls:
        receiver = call.func.value  # type: ignore[attr-defined]
        name = receiver.id if isinstance(receiver, ast.Name) else None
        if name in subcommand_of:
            subcommands[subcommand_of[name]].update(_option_names(call))
        else:
            common.update(_option_names(call))
    return common, subcommands, delegates


def launcher_options() -> set[str]:
    """Options the Isaac Lab launcher wrapper adds: its own and the pinned SDK's."""
    revision = pinned_isaaclab_revision()
    if revision != ISAACLAB_REVISION:
        raise ValueError(
            f"setup.py pins Isaac Lab {revision}; read the launcher options at that revision "
            f"and update {Path(__file__).name} (recorded for {ISAACLAB_REVISION})"
        )
    common, _, _ = declared_options(LAUNCHER)
    return common | ISAACLAB_LAUNCHER_OPTIONS


def commands(path: Path) -> list[list[str]]:
    """Tokenized command lines of the bash fences in a Markdown file."""
    result = []
    for block in re.findall(r"^\s*```bash\n(.*?)\n\s*```", path.read_text(), flags=re.S | re.M):
        for line in block.replace("\\\n", " ").splitlines():
            tokens = shlex.split(line, comments=True)
            while tokens and ENVIRONMENT_ASSIGNMENT.match(tokens[0]):
                tokens = tokens[1:]
            if tokens:
                result.append(tokens)
    return result


def check_command(tokens: list[str], source: str) -> bool:
    """Validate one command line; return whether it ran a repository script."""
    for token in tokens:
        candidate = token.split("::")[0]
        if candidate.startswith(REPOSITORY_DIRECTORIES) and not (ROOT / candidate).exists():
            raise ValueError(
                f"{source}: missing repository path {candidate} in: {shlex.join(tokens)}"
            )
    if tokens[0] not in {"python", "freecadcmd"} or tokens[1] == "-m":
        return False
    scripts = [index for index, token in enumerate(tokens) if token.endswith(".py")]
    if not scripts:
        return False
    index = scripts[0]
    script = ROOT / tokens[index]
    common, subcommands, delegates = declared_options(script)
    arguments = tokens[index + 1 :]
    if tokens[0] == "freecadcmd":
        # FreeCAD reads its own options until --pass and hands the script only the rest.
        arguments = arguments[arguments.index("--pass") + 1 :] if "--pass" in arguments else []
    allowed = set(common)
    if subcommands:
        if not arguments or arguments[0] not in subcommands:
            raise ValueError(f"{source}: {tokens[index]} needs one of {sorted(subcommands)} first")
        allowed |= subcommands[arguments[0]]
    if delegates:
        allowed |= launcher_options()
    for position, argument in enumerate(arguments):
        if not argument.startswith("-") or argument == "-":
            continue
        name = argument.split("=", 1)[0]
        if name not in allowed:
            raise ValueError(f"{source}: {tokens[index]} declares no option {name}")
        if name == "--robot" and tokens[index].startswith(("examples/", "docs/manual/examples/")):
            value = argument.split("=", 1)[1] if "=" in argument else arguments[position + 1]
            if not (ROBOT_CONFIGS / f"{value}.yaml").is_file():
                raise ValueError(f"{source}: no robot config {value}.yaml")
    return True


def main() -> None:
    count = 0
    for path in [ROOT / "README.md", *sorted(MANUAL.rglob("*.md"))]:
        for tokens in commands(path):
            count += check_command(tokens, path.relative_to(ROOT).as_posix())
    print(f"Checked {count} documented script commands; nothing was imported or run")


if __name__ == "__main__":
    main()
