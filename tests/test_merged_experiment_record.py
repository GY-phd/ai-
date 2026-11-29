# -*- coding: utf-8 -*-
"""The merged experiment record must cover all three parts of the history.

The platform's form has **one** field for the cloud experiment record.
The evidence, though, is in three places: the platform-loop rehearsal,
the decision-layer fine-tuning, and the root-cause research.

So they are merged into one document, and the form points at that
document.  This test checks that the merge really does cover all
three, and that the numbers in it are the numbers in the artefacts it
summarises - a merged record that quotes stale figures is worse than
no merged record at all.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import secret_scan  # noqa: E402

RUNS = ROOT / "runs" / "harness-offline"
MERGED = RUNS / "experiment_record.json"
REPORT = RUNS / "run_report.json"
LEDGER = RUNS / "ledger.jsonl"


class TestTheMergedRecordCoversEverything(unittest.TestCase):
    """The merged document is what the single link field points at."""

    def setUp(self):
        if not MERGED.is_file():
            self.skipTest("the merged record has not been built")
        self.record = json.loads(MERGED.read_text(encoding="utf-8"))

    def test_it_covers_the_rehearsal(self):
        """Every direction and every round is in there."""
        rehearsal = self.record["rehearsal"]
        self.assertEqual(3, len(rehearsal["datasets"]))
        for key in ("A", "B", "C"):
            self.assertIn(key, rehearsal["datasets"])
            block = rehearsal["datasets"][key]
            self.assertEqual(10, block["rounds"])
            self.assertIsNotNone(block["deployed"])
            self.assertIsNotNone(block["baseline"])

    def test_it_carries_at_least_three_complete_records(self):
        """The rule wants >=3 "read history - change - decide" chains."""
        rehearsal = self.record["rehearsal"]
        self.assertGreaterEqual(rehearsal["complete_record_count"], 3)
        for entry in rehearsal["complete_records"]:
            for field in ("hypothesis_claim", "change", "falsifier",
                          "decision", "validation_before", "validation_after"):
                self.assertTrue(entry.get(field),
                                "%s has no %s" % (entry.get("id"), field))

    def test_it_covers_the_decision_layer_finetune(self):
        """The sampler weights are part of the experimental history."""
        sft = self.record["decision_layer_finetune"]
        self.assertTrue(sft["sampler_weights"].startswith("trio://"))
        self.assertIn("Qwen", sft["base_model"])
        self.assertTrue((ROOT / sft["record"]).is_file(),
                        "the SFT record it cites is not in the repository")

    def test_it_covers_the_root_cause_research(self):
        """The research behind the fixes is part of the history too."""
        research = self.record["root_cause_research"]
        self.assertTrue(research["files"], "no research evidence is listed")
        for entry in research["files"]:
            self.assertTrue((ROOT / entry["file"]).is_file(),
                            "%s is listed but not in the repository"
                            % entry["file"])

    def test_the_numbers_match_the_artefacts(self):
        """A merged record that quotes stale figures is worse than none."""
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        for key, block in report["datasets"].items():
            merged = self.record["rehearsal"]["datasets"][key]
            deployed = block.get("deployed", {})
            self.assertEqual(deployed.get("deployed"),
                             merged.get("deployed"))
            self.assertEqual(deployed.get("baseline"), merged.get("baseline"))
            self.assertEqual(deployed.get("relative_gain"),
                             merged.get("relative_gain"))

    def test_the_complete_records_match_the_ledger(self):
        """Every ledger row that has all four parts is in the merge."""
        rows = []
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        expected = [row for row in rows
                    if row.get("hypothesis_claim") and row.get("change")
                    and row.get("falsifier") and row.get("decision")]
        merged = self.record["rehearsal"]["complete_records"]
        self.assertEqual(len(expected), len(merged))
        by_id = {entry["id"]: entry for entry in merged}
        for row in expected:
            entry = by_id.get(row["id"])
            self.assertIsNotNone(entry, "%s is missing from the merge"
                                 % row["id"])
            self.assertEqual(row["hypothesis"], entry["hypothesis"])
            self.assertEqual(row["decision"], entry["decision"])

    def test_it_carries_no_api_key(self):
        """The record is public. A key in it would leak it.

        The check is by **shape**, not by a list of known keys: a
        rotated key must be caught the day it is written, not the day
        somebody remembers to update this test.
        """
        text = MERGED.read_text(encoding="utf-8")
        for kind, matched, line in secret_scan.scan_text(text):
            self.fail("the merged record carries a %s secret at line %d"
                      % (kind, line))


if __name__ == "__main__":
    unittest.main()
