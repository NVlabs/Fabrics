"""Pytest configuration for fabrics-sim tests."""

import os

# The suite shares its host with other concurrent suites, and torch, OpenMP and the BLAS
# libraries size their thread pools to every core of it by default. Cap them here, before
# NumPy or Torch is first imported, so spawned workers and Kit children inherit the cap.
# Variables the environment already sets (CI's) are kept; DEX_TEST_THREADS raises the cap.
_TEST_THREADS = int(os.environ.get("DEX_TEST_THREADS", "4"))
if _TEST_THREADS < 1:
    raise ValueError(f"DEX_TEST_THREADS must be a positive thread count, got {_TEST_THREADS}")
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_name, str(_TEST_THREADS))

import torch  # noqa: E402 -- after the cap: the BLAS libraries read it when they load

torch.set_num_threads(_TEST_THREADS)
torch.set_num_interop_threads(_TEST_THREADS)
