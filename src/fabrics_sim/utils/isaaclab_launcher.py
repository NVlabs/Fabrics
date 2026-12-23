import argparse
import atexit
import os
import sys
from collections.abc import Callable
from contextlib import ExitStack
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.physics.physics_manager_cfg import PhysicsCfg
    from isaaclab.sim.simulation_cfg import SimulationCfg


def add_fabrics_isaaclab_args(parser: argparse.ArgumentParser) -> None:
    from isaaclab.app import add_launcher_args

    parser.allow_abbrev = False
    add_launcher_args(parser)
    parser.add_argument(
        "--physics",
        choices=("physx", "mjwarp", "newton_mjwarp", "ovphysx"),
        default="physx",
        help="Isaac Lab physics backend selector.",
    )


def _visualizer_list(args):
    visualizer = getattr(args, "visualizer", None) or []
    if isinstance(visualizer, str):
        return [part.strip().lower() for part in visualizer.split(",") if part.strip()]
    return [str(part).strip().lower() for part in visualizer if str(part).strip()]


def uses_visualizer(args):
    visualizer = _visualizer_list(args)
    return bool(visualizer) and "none" not in visualizer


def uses_kit_visualizer(args):
    return uses_visualizer(args)


class _SimulationApp:
    """Keep the public launcher alive for examples that close their app explicitly.

    The app also registers :meth:`close` with ``atexit``, so an example that never closes
    it still shuts its runtime down.
    """

    def __init__(
        self,
        runtime: ExitStack,
        is_running: Callable[[], bool] | None,
        sim_cfg: "SimulationCfg",
    ) -> None:
        self.sim_cfg = sim_cfg
        self._runtime = runtime
        self._is_running = is_running
        self._running = True
        atexit.register(self.close)

    def is_running(self) -> bool:
        return self._running and (self._is_running is None or self._is_running())

    def close(self) -> None:
        if self._running:
            self._running = False
            atexit.unregister(self.close)
            # A finally/atexit cleanup must not turn a failed example into success.
            error = sys.exception() or getattr(sys, "last_exc", None)
            if error is None:
                self._runtime.close()
            else:
                self._runtime.__exit__(type(error), error, error.__traceback__)


def publish_single_env_clone_plan(sim, asset_cfgs, *, env_spacing=1.0):
    """Publish the asset manifest before constructing a single environment."""
    from isaaclab.cloner import CloneCfg, clone_plan_from_env_0

    plan = clone_plan_from_env_0(CloneCfg(), asset_cfgs, 1, env_spacing)
    if sim.get_clone_plan() is not plan:
        raise RuntimeError("Clone plan was published to a different simulation")
    return plan


def launch_isaaclab_app(
    args: argparse.Namespace, sim_cfg: "SimulationCfg | None" = None
) -> _SimulationApp:
    """Launch and retain the resolved config, polling and explicit close for examples.

    Simulation contexts copy ``app.sim_cfg`` to preserve the launcher's viewer and
    device selections. A supplied config retains its solver settings when no
    physics selector is passed.
    """
    from isaaclab.app import launch_simulation
    from isaaclab.sim.simulation_cfg import SimulationCfg
    from isaaclab.utils import has_kit

    if not uses_visualizer(args) and not getattr(args, "enable_cameras", False):
        # Isaac Lab lets ENABLE_CAMERAS=1 enable the headless rendering
        # experience even when no visualizer is requested. These examples do
        # not use camera sensors, so no-visualizer runs should be pure physics.
        os.environ["ENABLE_CAMERAS"] = "0"
    launcher_args = vars(args).copy()
    if launcher_args.get("physics") is not None:
        launcher_args["physics"] = normalize_physics_backend(launcher_args["physics"])
    if sim_cfg is None:
        sim_cfg = SimulationCfg()
    with ExitStack() as runtime:
        runtime.enter_context(launch_simulation(sim_cfg, launcher_args))
        args.device = sim_cfg.device
        is_running = None
        if has_kit():
            from omni.kit.app import get_app

            is_running = get_app().is_running
        # pop_all hands the started runtime to the app, which outlives this block; a
        # failure before this line unwinds the runtime here instead.
        return _SimulationApp(runtime.pop_all(), is_running, sim_cfg)


def normalize_physics_backend(physics: str) -> str:
    aliases = {
        "mjwarp": "newton_mjwarp",
        # The examples' PhysX selector means Isaac Sim, not v3's automatic backend.
        "physx": "isaacsim_physx",
    }
    backend = aliases.get(physics, physics)
    if backend not in ("isaacsim_physx", "newton_mjwarp", "newton_vbd", "ovphysx"):
        raise ValueError(f"Invalid physics backend: {physics!r}")
    return backend


def physics_cfg_from_args(args: argparse.Namespace) -> "PhysicsCfg":
    """Resolve the example's explicit backend through public launch validation."""
    from isaaclab.app import validate_launch
    from isaaclab.physics.physics_manager_cfg import PhysicsCfg

    cfg = SimpleNamespace(physics=PhysicsCfg())
    validate_launch(cfg, {"physics": normalize_physics_backend(args.physics)})
    return cfg.physics
