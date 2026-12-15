"""Shared USD variant selection rules for controllers and simulators."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd


def merge_usd_variants(
    shared: Mapping[str, str] | None, overrides: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Merge consumer-specific choices without losing shared asset selections."""
    selections = dict(shared or {})
    selections.update(overrides or {})
    for name, value in selections.items():
        if not isinstance(name, str) or not name or not isinstance(value, str) or not value:
            raise ValueError(
                f"USD variant names and selections must be nonempty strings: {name!r}={value!r}"
            )
    return selections


def validate_usd_variant(prim: "Usd.Prim", name: str, selection: str) -> None:
    """Reject unknown variant sets and selections before constructing a consumer."""
    if not prim:
        raise ValueError("USD needs a valid default prim for variant selection")
    variants = prim.GetVariantSets()
    if not variants.HasVariantSet(name):
        raise ValueError(f"USD {prim.GetPath()} has no variant set {name!r}")
    names = variants.GetVariantSet(name).GetVariantNames()
    if selection not in names:
        raise ValueError(
            f"USD {prim.GetPath()} has no {name} variant {selection!r}; available variants: {names}"
        )
