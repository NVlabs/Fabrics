"""``ensure_warp_torch`` — the shim that guarantees a usable ``wp.torch``.

Warp only ships a real ``warp.torch`` submodule on some versions; where it is
absent the shim aliases the namespace onto ``wp`` itself so callers can use one
import path either way. Both branches are exercised against a stub rather than
the installed Warp: Warp defines a module-level ``__getattr__`` that lazily
re-imports ``warp.torch``, so deleting the attribute does not actually produce
the "missing" state the fallback branch handles.
"""
import types

import pytest
import warp as wp

from fabrics_sim.utils import rotation_utils, warp_compat


def test_aliases_namespace_when_warp_lacks_torch(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Warp without a torch submodule gets ``wp.torch`` aliased onto itself."""
    stub = types.SimpleNamespace()
    monkeypatch.setattr(warp_compat, "wp", stub)

    result = warp_compat.ensure_warp_torch()

    assert result is stub
    assert stub.torch is stub


def test_keeps_existing_warp_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real ``warp.torch`` is returned untouched — aliasing over it would
    replace the genuine torch-interop namespace with the Warp root module."""
    real_torch_namespace = object()
    stub = types.SimpleNamespace(torch=real_torch_namespace)
    monkeypatch.setattr(warp_compat, "wp", stub)

    result = warp_compat.ensure_warp_torch()

    assert result is real_torch_namespace
    assert stub.torch is real_torch_namespace


def test_rotation_utils_leaves_warp_torch_available() -> None:
    """Importing rotation_utils runs the shim, so ``wp.torch`` resolves however
    the installed Warp provides it."""
    assert rotation_utils.wp is wp
    assert hasattr(wp, "torch")
