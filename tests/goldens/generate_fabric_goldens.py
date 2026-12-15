#!/usr/bin/env python3
"""Regenerate fabric parser/behavior goldens from the current checkout."""

import argparse

from tests.fabric_golden_utils import DEFAULT_DEVICE, ROBOT_NAMES, write_goldens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="Torch/Warp device to use, default: %(default)s",
    )
    parser.add_argument(
        "--robots",
        nargs="+",
        default=list(ROBOT_NAMES),
        help="Robot config stems to regenerate.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path. Defaults to tests/goldens/fabric_behavior_goldens.json.",
    )
    args = parser.parse_args()

    path = write_goldens(args.output, args.robots, device=args.device)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
