"""Publish complete UTF-8 analysis files without replacing existing evidence."""

import json
import os
import tempfile
from pathlib import Path


def put_text(path: Path, content: str) -> None:
    """An identical retry succeeds. Concurrent writers cannot replace a published file."""
    data = content.encode("utf-8")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Existing result differs: {path}") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    put_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_rows(path: Path, rows) -> None:
    put_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
