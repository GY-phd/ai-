# -*- coding: utf-8 -*-
"""Compare two offline rehearsal reports, profile by profile.

The comparison is on the metric the platform scores: the final
adopted model's value against the platform's static baseline, and the
number of rounds that were adopted.

Run:

    python tools/compare_rehearsals.py runs/harness-offline-v11 runs/harness-offline-v12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path):
    report = json.loads((Path(path) / "run_report.json").read_text(encoding="utf-8"))
    return report


def profiles(report):
    """The per-profile summary, whichever shape the report uses."""
    out = {}
    for key in ("profiles", "datasets", "results"):
        section = report.get(key)
        if isinstance(section, dict):
            for name, value in section.items():
                if isinstance(value, dict):
                    out[name] = value
    return out


def summary(path):
    report = load(path)
    data = profiles(report)
    print("=== %s ===" % path)
    for name in sorted(data):
        entry = data[name]
        base = entry.get("baseline") or {}
        best = entry.get("optimised") or entry.get("best") or {}
        base_value = base.get("primary_value")
        best_value = best.get("primary_value")
        gain = entry.get("gain")
        rounds = entry.get("rounds")
        adopted = entry.get("adopted_rounds")
        print("  %s  baseline=%s  final=%s  gain=%s  rounds=%s adopted=%s"
              % (name,
                 "%.4f" % base_value if isinstance(base_value, (int, float)) else "?",
                 "%.4f" % best_value if isinstance(best_value, (int, float)) else "?",
                 ("%+.4f" % gain) if isinstance(gain, (int, float)) else "?",
                 rounds, adopted))
        hypotheses = entry.get("hypotheses")
        if isinstance(hypotheses, list):
            seen = []
            for item in hypotheses:
                key = item.get("hypothesis") or item.get("key")
                if key and key not in seen:
                    seen.append(key)
            print("     hypotheses: %d distinct -> %s" % (len(seen), ", ".join(seen)))
    return data


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)
    for path in args.paths:
        summary(path)
        print()


if __name__ == "__main__":
    main()
