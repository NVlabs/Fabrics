#!/usr/bin/env python3
"""Entrypoint for the Isaac Lab sinusoidal tracking example."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "isaac_sinusoidal_tracking_example.py"),
        run_name="__main__",
    )
