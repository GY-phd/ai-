# -*- coding: utf-8 -*-
"""Load ``.env.local`` into the environment for a local run.

The credentials live in ``.env.local`` rather than in the shell, so a
run has to read them from there.  Existing environment variables win:
an explicit setting on the command line is a deliberate override and
this file must not silently undo it.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env.local"


def load(path: Path | None = None) -> dict:
    """Export the file's settings; return what was applied."""
    path = path or ENV_FILE
    if not path.is_file():
        return {}
    applied = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        applied[key] = value
        os.environ.setdefault(key, value)
    return applied


if __name__ == "__main__":
    for name, value in load().items():
        print("%s = %s" % (name, "*" * 6 if "KEY" in name else value))
