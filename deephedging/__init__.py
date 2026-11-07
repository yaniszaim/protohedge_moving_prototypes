"""Package shim for the research modules kept at the repository root.

The upstream project uses a flat source tree. Extending the package search path
keeps those imports working without the former self-referential filesystem
symlink, which caused recursive test discovery and was not reproducible in Git.
"""

from pathlib import Path


_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in __path__:
    __path__.append(str(_ROOT))

