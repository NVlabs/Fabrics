#!/usr/bin/env python3
"""Compatibility wrapper for the promoted sinusoidal tracking example."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "examples"
            / "isaac_sinusoidal_tracking_example.py"
        ),
        run_name="__main__",
    )
