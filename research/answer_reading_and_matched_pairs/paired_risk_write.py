"""Install a deterministic small artifact only after a complete successful write."""

import json
from number_controls import OUT


def put_text(name, content):
    path = OUT / name
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Existing result differs: {name}")
        return
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(content)
    tmp.replace(path)


def put_json(name, obj):
    put_text(name, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def write_rows(name, rows):
    put_text(name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
