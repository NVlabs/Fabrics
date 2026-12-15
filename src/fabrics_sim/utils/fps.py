"""Small throughput helper for examples."""

import atexit
import time


class FpsMeter:
    def __init__(self, enabled=False, label="loop", num_envs=1, report_interval_s=5.0):
        self.enabled = bool(enabled)
        self.label = label
        self.num_envs = int(num_envs)
        self.report_interval_s = float(report_interval_s)
        self.steps = 0
        self.start_time = time.perf_counter()
        self._last_report_time = self.start_time
        self._last_reported_steps = -1
        if self.enabled:
            atexit.register(self.report)

    def tick(self, steps=1):
        if self.enabled:
            self.steps += int(steps)
            now = time.perf_counter()
            if (
                self.report_interval_s > 0.0
                and now - self._last_report_time >= self.report_interval_s
            ):
                self.report(now=now)

    def rates(self, *, now=None):
        if now is None:
            now = time.perf_counter()
        elapsed = max(now - self.start_time, 1.0e-9)
        env_steps = self.steps * self.num_envs
        return {
            "env_fps": env_steps / elapsed,
            "control_fps": self.steps / elapsed,
            "env_steps": env_steps,
            "control_steps": self.steps,
            "num_envs": self.num_envs,
            "wallclock": elapsed,
        }

    def status_fields(self):
        if not self.enabled:
            return []
        rates = self.rates()
        return [
            "env_fps",
            f"{rates['env_fps']:.2f}",
            "control_fps",
            f"{rates['control_fps']:.2f}",
        ]

    def report(self, *, now=None):
        if not self.enabled:
            return
        if self.steps == self._last_reported_steps:
            return
        if now is None:
            now = time.perf_counter()
        rates = self.rates(now=now)
        self._last_report_time = now
        self._last_reported_steps = self.steps
        print(
            f"[fps] {self.label} fps={rates['env_fps']:.2f} "
            f"env_steps={rates['env_steps']} "
            f"control_steps={rates['control_steps']} "
            f"num_envs={rates['num_envs']} "
            f"wallclock={rates['wallclock']:.3f}s "
            f"control_fps={rates['control_fps']:.2f}",
            flush=True,
        )
