"""Load the unmodified ProtoHedge reference code as the ``deephedging`` package.

The authors' code in ``protohedge-main/`` imports itself as ``deephedging``.
The repository root also has a ``deephedging/`` shim that points at the
PyTorch port, so this loader registers ``protohedge-main/`` under that name
before anything else is imported.  No file in ``protohedge-main/`` is changed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ORIGINAL = REPO / "protohedge-main"


def install():
    """Register ``protohedge-main`` as ``deephedging`` and return the module."""
    existing = sys.modules.get("deephedging")
    if existing is not None:
        paths = [Path(p).resolve() for p in getattr(existing, "__path__", [])]
        if paths != [ORIGINAL.resolve()]:
            raise RuntimeError(
                "A different 'deephedging' package is already imported: %s" % paths
            )
        return existing
    spec = importlib.util.spec_from_file_location(
        "deephedging",
        ORIGINAL / "__init__.py",
        submodule_search_locations=[str(ORIGINAL)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["deephedging"] = module
    spec.loader.exec_module(module)
    return module


def code_fingerprint() -> dict:
    """SHA-256 of every reference source file, for provenance records."""
    out = {}
    for path in sorted(ORIGINAL.glob("*.py")):
        out[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    combined = hashlib.sha256("".join(out[k] for k in sorted(out)).encode()).hexdigest()
    return {"files": out, "combined": combined}
