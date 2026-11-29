# -*- coding: utf-8 -*-
"""Find credentials in files that are about to be published.

The rule for this project is simple: an API key lives in
``.env.local`` and nowhere else.  A key that reaches the repository,
the source archive or the delivery package is a published key, and
publishing it means it has to be rotated.

The check used to be a list of literal key strings.  That worked
right up to the moment a **new** key was created: the checker did not
know about it, so it kept reporting the repository as clean while the
new key sat in a committed file.

So the check is a **shape** now, not a list of values.  A credential is
recognised by its prefix and length, not by its exact text.  A rotated
key is caught the day it is written, without anyone updating this
file.
"""
from __future__ import annotations

import re
from pathlib import Path

# (name, pattern)
#
# The patterns are deliberately anchored on the vendor prefix or the
# vendor's key shape, which is what makes this robust: the *shape* of
# a key does not change when the key is rotated.
#
# A SwanLab key has no prefix to anchor on, so its shape is used
# instead: exactly 21 characters, mixed case, containing a digit.
#
# The length is what keeps it apart from the neighbouring tokens that
# also look like keys.  A Baidu share code is 22 characters and a
# git SHA is 40, so both sit outside the window; the digit requirement
# keeps it apart from a class name such as
# ``BaseHTTPRequestHandler``, which is 22 characters of mixed case.
SECRET_PATTERNS = (
    ("pytrio", re.compile(r"trio_[A-Za-z0-9]{16,}")),
    ("swanlab",
     re.compile(r"(?<![A-Za-z0-9/])"
                r"(?=[A-Za-z0-9]{21}(?![A-Za-z0-9]))"
                r"(?=[A-Za-z0-9]{0,20}[0-9])"
                r"(?=[A-Za-z0-9]{0,20}[a-z])"
                r"(?=[A-Za-z0-9]{0,20}[A-Z])"
                r"[A-Za-z0-9]{21}(?![A-Za-z0-9])")),
)

# Text files that may legitimately contain something that looks like a
# key.  The scanner reads them to be sure they do not, but a hit there
# is reported with the file and the line so a human can judge it.
TEXT_SUFFIXES = {".md", ".txt", ".py", ".json", ".jsonl", ".yml", ".yaml",
                 ".cfg", ".ini", ".toml", ".sh", ".ps1", ".html", ".csv",
                 # A ``.docx`` is a ZIP of XML parts, so the XML has to
                 # be read too - otherwise a key in the document body
                 # would ship while every text check stayed silent.
                 ".xml"}


def find_secrets(text: str) -> list:
    """Every secret-looking span in ``text``.

    Returns ``(kind, matched_text, line_number)`` triples.  The matched
    text is returned in full so the caller can decide what to do with
    it; the caller is responsible for not printing it.
    """
    hits = []
    for kind, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            hits.append((kind, match.group(0), line))
    return hits


def scan_text(text: str) -> list:
    """``find_secrets`` over one string.

    Both patterns are specific enough to be used directly: the SwanLab
    shape requires a digit and both cases, so ordinary identifiers do
    not fire.
    """
    return find_secrets(text)


def scan_file(path: Path) -> list:
    """``find_secrets`` over one file.  Unreadable files are skipped."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    return find_secrets(text)


def scan_tree(root: Path, suffixes=None) -> dict:
    """Every secret-looking span under ``root``.

    Returns ``{relative path: [(kind, text, line), ...]}``.  Only files
    with a text-ish suffix are read.
    """
    suffixes = suffixes or TEXT_SUFFIXES
    found = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in suffixes:
            continue
        if any(part in {".git", "__pycache__", ".venv", ".pytest_cache",
                        "node_modules"} for part in path.parts):
            continue
        hits = scan_file(path)
        if hits:
            found[str(path.relative_to(root))] = hits
    return found


def redact(text: str) -> str:
    """The text with every secret-looking span replaced by a marker.

    Used when a document has to quote a key: the prefix is kept so a
    reader can tell which key it was, the rest is gone.
    """
    def _replace(match):
        kind = "pytrio" if match.group(0).startswith("trio_") else "swanlab"
        return kind + "_<redacted>"

    redacted = text
    for kind, pattern in SECRET_PATTERNS:
        redacted = pattern.sub(_replace, redacted)
    return redacted
