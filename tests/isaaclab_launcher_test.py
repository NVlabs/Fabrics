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
    from isaaclab_isaacsim.physics import PhysxCfg

    state = RuntimeState()

    def resolve_launcher(path: str) -> type:
        class Launcher(native.SimulationLauncher):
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
def test_launch_retains_config_and_owns_runtime(
    physics: str,
    visualizer: str,
    kit: bool,
    runtime_boundary: RuntimeState,
) -> None:
    from isaaclab_isaacsim.physics import PhysxCfg

    args = SimpleNamespace(
        physics=physics, visualizer=[visualizer], device="cpu", max_visible_envs=3
    )
    app = launch_isaaclab_app(args)
    try:
        sim_cfg = app.sim_cfg.replace(dt=0.01)
        assert sim_cfg.dt == 0.01
        assert sim_cfg.device == "cpu"
        assert sim_cfg is not app.sim_cfg
        assert [viewer.backend.visualizer_type for viewer in sim_cfg.visualizer_cfgs] == (
            [] if visualizer == "none" else ["newton" if visualizer == "newton_gl" else visualizer]
        )
        assert all(viewer.max_visible_envs == 3 for viewer in sim_cfg.visualizer_cfgs)
        assert type(sim_cfg.physics) is type(physics_cfg_from_args(args))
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


def test_launch_retains_supplied_solver_and_resolves_optional_device(
    runtime_boundary: RuntimeState,
) -> None:
    from isaaclab.sim.simulation_cfg import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg

    cfg = SimulationCfg(device="cpu", physics=NewtonCfg(), dt=0.02)
    cfg.physics.solver_cfg.iterations = 7
    args = SimpleNamespace(device=None, visualizer=["none"])
    app = launch_isaaclab_app(args, cfg)
    try:
        assert app.sim_cfg is cfg
        assert args.device == "cpu"
        assert cfg.physics.solver_cfg.iterations == 7
        assert cfg.dt == 0.02
        assert cfg.visualizer_cfgs == []
        assert runtime_boundary.started == []
    finally:
        app.close()


@pytest.mark.parametrize("own_app", [False, True])
@pytest.mark.parametrize("viewer", [False, True])
@pytest.mark.parametrize("physics", ["physx", "newton_mjwarp"])
def test_robot_runtime_passes_resolved_viewers_to_simulation(
    monkeypatch: pytest.MonkeyPatch,
    runtime_boundary: RuntimeState,
    own_app: bool,
    viewer: bool,
    physics: str,
) -> None:
    import isaaclab.sim as sim_utils
    from isaaclab.sim.simulation_cfg import SimulationCfg

    import fabrics_sim.visualization.isaaclab_robot_runtime as robot_runtime

    class ContextBoundary(Exception):
        pass

    configs: list[SimulationCfg] = []

    def capture_context(*, sim_cfg: SimulationCfg, **kwargs: bool) -> None:
        configs.append(sim_cfg)
        raise ContextBoundary

    monkeypatch.setattr(sim_utils, "build_simulation_context", capture_context)
    monkeypatch.setattr(robot_runtime, "runtime_variant_selections", lambda *args: {})
    args = SimpleNamespace(
        physics=physics, device="cpu", visualizer=["kit"] if viewer else ["none"]
    )
    physics_cfg = None
    if physics == "newton_mjwarp":
        physics_cfg = physics_cfg_from_args(args)
        physics_cfg.solver_cfg.iterations = 7
    app = None
    if not own_app:
        app = launch_isaaclab_app(args)
    runtime = robot_runtime.IsaacLabRobotRuntime.__new__(robot_runtime.IsaacLabRobotRuntime)
    try:
        with pytest.raises(ContextBoundary):
            runtime.__init__(
                "unused",
                "unused",
                1,
                "cpu",
                None,
                0,
                [],
                robot_usd_path="unused.usda",
                asset_tree="fixture",
                simulation_app=app,
                viewer_enabled=viewer,
                physics_dt=0.02,
                physics_cfg=physics_cfg,
            )
        assert len(configs) == 1
        assert configs[0].dt == 0.02
        assert configs[0].device == "cpu"
        assert [cfg.backend.visualizer_type for cfg in configs[0].visualizer_cfgs] == (
            ["kit"] if viewer else []
        )
        if physics_cfg is None:
            assert type(configs[0].physics).__name__ == "PhysxCfg"
        else:
            assert configs[0].physics is physics_cfg
            assert configs[0].physics.solver_cfg.iterations == 7
        assert configs[0] is not runtime.simulation_app.sim_cfg
    finally:
        runtime.simulation_app.close()
    assert runtime_boundary.closed == ([0] if physics == "physx" or viewer else [])
