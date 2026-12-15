"""Exercise the public Isaac Lab launcher without starting its native runtimes."""

import sys
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from fabrics_sim.utils.isaaclab_launcher import launch_isaaclab_app, physics_cfg_from_args

pytest.importorskip("isaaclab")


@dataclass
class RuntimeState:
    started: list[str] = field(default_factory=list)
    running: bool = True
    closed: list[int] = field(default_factory=list)


@pytest.mark.parametrize(
    "physics,expected",
    [
        ("physx", "PhysxCfg"),
        ("mjwarp", "NewtonCfg"),
        ("newton_mjwarp", "NewtonCfg"),
        ("ovphysx", "OvPhysxCfg"),
    ],
)
def test_physics_selection_preserves_explicit_backend(physics: str, expected: str) -> None:
    args = SimpleNamespace(physics=physics, visualizer=["none"])
    assert type(physics_cfg_from_args(args)).__name__ == expected


@pytest.fixture
def runtime_boundary(monkeypatch: pytest.MonkeyPatch) -> RuntimeState:
    """Fake the native launchers Isaac Lab resolves by path, recording which ones it starts."""
    import isaaclab.app.sim_launcher as native
    import isaaclab.utils
    from isaaclab_physx.physics import PhysxCfg

    state = RuntimeState()

    def resolve_launcher(path: str) -> type:
        class Launcher:
            device = None

            def __init__(self, args: dict[str, str | bool | int | list[str] | None]) -> None:
                state.started.append(path)

            def close(self, exit_code: int) -> None:
                state.closed.append(exit_code)
                state.running = False

        return Launcher

    monkeypatch.setattr(native, "string_to_callable", resolve_launcher)
    monkeypatch.setattr(isaaclab.utils, "has_kit", lambda: PhysxCfg.launcher_type in state.started)
    monkeypatch.setitem(
        sys.modules,
        "omni.kit.app",
        SimpleNamespace(get_app=lambda: SimpleNamespace(is_running=lambda: state.running)),
    )
    monkeypatch.delenv("LIVESTREAM", raising=False)
    monkeypatch.setenv("ENABLE_CAMERAS", "0")
    return state


@pytest.mark.parametrize(
    "physics,visualizer,kit",
    [
        ("physx", "none", True),
        ("physx", "kit", True),
        ("mjwarp", "none", False),
        ("newton_mjwarp", "newton_gl", False),
        ("ovphysx", "none", False),
    ],
)
def test_launch_publishes_settings_and_owns_runtime(
    physics: str,
    visualizer: str,
    kit: bool,
    runtime_boundary: RuntimeState,
) -> None:
    from isaaclab.app.settings_manager import get_settings_manager
    from isaaclab_physx.physics import PhysxCfg

    args = SimpleNamespace(
        physics=physics, visualizer=[visualizer], device="cpu", max_visible_envs=3
    )
    app = launch_isaaclab_app(args)
    try:
        settings = get_settings_manager()
        assert settings.get("/isaaclab/visualizer/types") == (
            "" if visualizer == "none" else visualizer
        )
        assert settings.get("/isaaclab/visualizer/disable_all") is (visualizer == "none")
        assert settings.get("/isaaclab/visualizer/max_visible_envs") == 3
        # Kit is the only native launcher these selections start.
        assert runtime_boundary.started == ([PhysxCfg.launcher_type] if kit else [])
        assert app.is_running()
        if kit:
            runtime_boundary.running = False
            assert not app.is_running()
    finally:
        app.close()
    assert not app.is_running()
    assert runtime_boundary.closed == [0] * len(runtime_boundary.started)
    closed = list(runtime_boundary.closed)
    app.close()
    assert runtime_boundary.closed == closed


@pytest.mark.parametrize(
    "failure,exit_code",
    [(RuntimeError("simulation failed"), 1), (SystemExit(7), 7), (KeyboardInterrupt(), 130)],
)
def test_close_preserves_active_failure_status(
    runtime_boundary: RuntimeState, failure: BaseException, exit_code: int
) -> None:
    app = launch_isaaclab_app(SimpleNamespace(physics="physx", visualizer=["none"], device="cpu"))
    with pytest.raises(type(failure)):
        try:
            raise failure
        finally:
            app.close()
    assert runtime_boundary.closed == [exit_code]


def test_launch_rejects_invalid_backend_without_starting_runtime(
    runtime_boundary: RuntimeState,
) -> None:
    with pytest.raises(ValueError, match="physics"):
        launch_isaaclab_app(SimpleNamespace(physics="invalid", visualizer=["none"], device="cpu"))
    assert runtime_boundary.started == []
