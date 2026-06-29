"""Recompress a .pptx package in-place.

PowerPoint files are ZIP archives. This helper rewrites the archive using
standard deflate compression while preserving all package entries.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path


def rezip(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() != ".pptx":
        raise ValueError("Expected a .pptx file")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pptx") as tmp:
        temp_path = Path(tmp.name)

    try:
        with zipfile.ZipFile(path, "r") as source:
            entries = source.infolist()
            with zipfile.ZipFile(
                temp_path,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            ) as target:
                for entry in entries:
                    target.writestr(entry, source.read(entry.filename))

        shutil.move(str(temp_path), str(path))
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python scripts/rezip.py <presentation.pptx>")
        return 2

    rezip(Path(sys.argv[1]))
    print(f"Recompressed {sys.argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
