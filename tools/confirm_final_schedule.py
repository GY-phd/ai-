# -*- coding: utf-8 -*-
"""Confirm the final schedules across **several seeds**.

Why
---
The single-seed sweep separates the candidates clearly, but the
differences between neighbouring schedules are only a few percent, and
a schedule chosen as the argmax of one seed is a schedule fitted to
that seed.  This script re-runs the finalists over a set of seeds and
reports the mean, the spread and the **worst** case, and it selects on
the mean with the worst case as the tie-break.

The simulator used here is the one that reproduces the v11 rehearsal
exactly (456.42 RMSE on profile B), so the numbers it produces are
comparable with the rehearsal's.

Run::

    python tools/confirm_final_schedule.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contest_baselines.adapters.hypotheses import (  # noqa: E402
    BATCH_MIXING_SCALES,
    CAPACITY,
    MORE_DATA_HELPS,
    RARE_CLASS_NEEDS_THE_LOSS,
    RARE_CLASS_UNDERWEIGHTED,
    SCALE_SWAMPING_SIGNAL,
    TAIL_UNDERWEIGHTED,
    UNCONVERGED,
    UNIT_IS_CONFOUNDER,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_a_sequential import simulate as simulate_a  # noqa: E402
from sweep_b_schedule import simulate as simulate_b  # noqa: E402

#: The finalists, from the single-seed sweep.
A_CANDIDATES = {
    "slog first": [
        SCALE_SWAMPING_SIGNAL, MORE_DATA_HELPS, UNCONVERGED,
        RARE_CLASS_NEEDS_THE_LOSS, CAPACITY, RARE_CLASS_UNDERWEIGHTED,
        BATCH_MIXING_SCALES],
}

B_CANDIDATES = {
    "lr, more-data, unit, cap, tail": [
        UNCONVERGED, MORE_DATA_HELPS, UNIT_IS_CONFOUNDER,
        CAPACITY, TAIL_UNDERWEIGHTED],
    "more-data first (v11)": [
        MORE_DATA_HELPS, UNCONVERGED, TAIL_UNDERWEIGHTED,
        UNIT_IS_CONFOUNDER, CAPACITY],
}


def summarise(values, higher_is_better):
    return {
        "mean": statistics.fmean(values),
        "spread": (max(values) - min(values)) if values else 0.0,
        "worst": min(values) if higher_is_better else max(values),
        "values": values,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,7,13,29,101")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    seeds = [int(value) for value in args.seeds.split(",")]

    print("=== profile A (higher drift F1 is better) ===")
    a_rows = []
    for name, bank in A_CANDIDATES.items():
        for step in (-3, 0, 7, 10):
            values = []
            for seed in seeds:
                values.append(simulate_a(bank, step, 90, seed=seed)["final_drift"])
            stats = summarise(values, True)
            a_rows.append({"order": name, "step": step, **stats})
            print("  %-16s step=%-4d mean=%.4f spread=%.4f worst=%.4f"
                  % (name, step, stats["mean"], stats["spread"], stats["worst"]))

    print("\n=== profile B (lower RMSE is better) ===")
    b_rows = []
    for name, bank in B_CANDIDATES.items():
        for step in (7, 10, 14):
            values = []
            for seed in seeds:
                values.append(simulate_b(
                    bank, step, seed=seed,
                    base_overrides={"the-parent-was-left-unconverged": 90}
                )["final"])
            stats = summarise(values, False)
            b_rows.append({"order": name, "step": step, **stats})
            print("  %-28s step=%-4d mean=%.4f spread=%.4f worst=%.4f"
                  % (name, step, stats["mean"], stats["spread"], stats["worst"]))

    a_best = sorted(a_rows, key=lambda row: (-row["mean"], row["worst"]))[0]
    b_best = sorted(b_rows, key=lambda row: (row["mean"], row["worst"]))[0]
    print("\n=== chosen (best mean, worst case as tie-break) ===")
    print("  A: %s step=%s  mean drift=%.4f  worst=%.4f"
          % (a_best["order"], a_best["step"], a_best["mean"], a_best["worst"]))
    print("  B: %s step=%s  mean rmse=%.4f  worst=%.4f"
          % (b_best["order"], b_best["step"], b_best["mean"], b_best["worst"]))

    out = Path(args.out or (ROOT / "art" / "confirm_final_schedule.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"A": a_rows, "B": b_rows,
                               "chosen": {"A": a_best, "B": b_best}},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
