"""Whether the installed Rust extension (``packages/units_rs``) is the one this checkout's sources make.

Rust runs the tax-unit rules and the tax calculator by default (``CF_UNITS_ENGINE``, ``CF_TAX_ENGINE``), so a build left
over from older sources, after a pull say, would be used without a word. ``build.rs`` stamps each build with a hash of its
sources; :func:`problem` compares that with the checkout's, and the engines run Python when they differ.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

CRATE = Path(__file__).resolve().parents[4] / "packages" / "units_rs"
INSTALL = "uv pip install ./packages/units_rs"


@lru_cache(maxsize=1)
def source_hash() -> str | None:
    """The hash ``build.rs`` stamps, from this checkout; None where the crate's sources are not there."""
    if not (CRATE / "build.rs").exists():
        return None
    files = sorted([f"rust/{p.name}" for p in (CRATE / "rust").glob("*.rs")] + ["Cargo.lock", "Cargo.toml", "build.rs"])
    h = hashlib.md5(usedforsecurity=False)
    for f in files:
        h.update(f.encode() + b"\0" + (CRATE / f).read_bytes() + b"\0")
    return h.hexdigest()


def problem(ext) -> str | None:
    """Why ``ext`` (the ``units_rs`` module, or None) should not be used, or None if it is fine."""
    if ext is None:
        return f"the units_rs extension is not installed ({INSTALL})"
    want = source_hash()
    if want is not None and getattr(ext, "SOURCE_HASH", None) != want:
        return f"the installed units_rs extension was built from other sources than this checkout's; rebuild it ({INSTALL})"
    return None
