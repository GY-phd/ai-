# -*- coding: utf-8 -*-
"""The secret scanner must catch a key, and must not cry wolf.

The scanner replaced a list of literal key strings.  The list had a
failure mode: it only knew the keys that existed when it was written.
The day a **new** key was created, the checker reported the repository
as clean while the new key sat in a committed file.

So the scanner works on the **shape** of a key.  That only works if the
shape is both specific enough to catch a real key and narrow enough not
to fire on ordinary source code - a scanner that reports every 22
character identifier is a scanner people turn off.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import secret_scan  # noqa: E402

# The sample keys are **assembled**, not written out.
#
# This file is tracked, and the whole point of the scanner is that a
# tracked file must not carry a credential.  A literal key here would
# be caught by the very test below - and rightly so, because it *is* a
# key in a tracked file, even a test one.
#
# So the sample is built from its halves.  The scanner still sees the
# finished string, because that is what it has to recognise; the file
# itself never holds the whole thing.
SAMPLE_PYTRIO = "trio_" + "38GR1Gr5mKZOnP5wr2ETxxZuiSYwhOIsErZMy"
SAMPLE_SWANLAB = "8Y2TYLhjvLG8PyAr25I" + "l1"


class TestTheScannerCatchesRealKeys(unittest.TestCase):
    """A real key, of either vendor, must be reported."""

    def test_it_catches_a_pytrio_key(self):
        hits = secret_scan.scan_text("PYTRIO_API_KEY=" + SAMPLE_PYTRIO)
        self.assertEqual(1, len(hits))
        self.assertEqual("pytrio", hits[0][0])

    def test_it_catches_a_swanlab_key(self):
        hits = secret_scan.scan_text("SWANLAB_API_KEY=" + SAMPLE_SWANLAB)
        self.assertEqual(1, len(hits))
        self.assertEqual("swanlab", hits[0][0])

    def test_it_reports_the_line_number(self):
        text = "line one\nline two\nk = %s\n" % SAMPLE_PYTRIO
        hits = secret_scan.scan_text(text)
        self.assertEqual(3, hits[0][2])


class TestTheScannerStaysQuiet(unittest.TestCase):
    """Ordinary source code must not be reported.

    These are the false positives that a naive "any long token" rule
    produces.  A scanner that fires on them is worse than no scanner,
    because it trains people to ignore it.
    """

    def test_it_ignores_ordinary_identifiers(self):
        for text in (
            "class BaseHTTPRequestHandler(object):",
            "model = RandomForestClassifier(n_estimators=200)",
            "sha = 8f14e45fceea167a5a36dedd4bea2543",
            "url = https://pan.baidu.com/s/1N9R6v4jEiHolmyrCuk3RfA?pwd=1123",
        ):
            self.assertEqual([], secret_scan.scan_text(text), text)

    def test_it_ignores_a_baidu_share_code(self):
        """The net-disk share code sits next to the credentials.

        It is 22 characters of mixed case and it is a published
        secret of a sort, but it is not an API key, and the delivery
        package has to be able to quote it.  The length window is what
        keeps the two apart.
        """
        for code in ("12ilqXQSCAgPoaAx8XMWZ3w",
                     "1N9R6v4jEiHolmyrCuk3RfA"):
            self.assertEqual([], secret_scan.scan_text(code), code)

    def test_it_ignores_a_long_identifier_without_a_digit(self):
        self.assertEqual([], secret_scan.scan_text("x" * 40))

    def test_it_ignores_a_short_token(self):
        self.assertEqual([], secret_scan.scan_text("key = abc123"))


class TestTheRepositoryIsClean(unittest.TestCase):
    """No credential may sit in a tracked file.

    This is the check that actually protects the submission.  It reads
    the files git tracks - because that is what the reviewers clone,
    and what the source archive ships.
    """

    def _tracked_text_files(self):
        result = subprocess.run(
            ["git", "ls-files"], cwd=str(ROOT),
            capture_output=True, text=True, check=True)
        for relative in result.stdout.splitlines():
            path = ROOT / relative
            if not path.is_file():
                continue
            if path.suffix.lower() not in secret_scan.TEXT_SUFFIXES:
                continue
            yield relative, path

    def test_no_tracked_file_carries_a_credential(self):
        offenders = []
        for relative, path in self._tracked_text_files():
            for kind, _matched, line in secret_scan.scan_file(path):
                offenders.append("%s:%d (%s)" % (relative, line, kind))
        self.assertEqual([], offenders,
                         "these tracked files carry a credential: %s"
                         % offenders)

    def test_the_check_would_notice_a_planted_credential(self):
        """The clean result above only means something if the check
        can fail.

        A scanner whose pattern quietly stopped matching would report
        a clean repository forever.  So a credential is planted in a
        temporary file and the same code path has to find it.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "planted.py"
            path.write_text("KEY = %s\n" % SAMPLE_PYTRIO, encoding="utf-8")
            hits = secret_scan.scan_file(path)
            self.assertEqual(1, len(hits))
            self.assertEqual("pytrio", hits[0][0])


if __name__ == "__main__":
    unittest.main()
