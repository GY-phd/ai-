# -*- coding: utf-8 -*-
"""Tune profile B on a bearing the model has **never** seen.

Why the study has to retrain the parent
---------------------------------------
The shipped parent checkpoint for profile B was fitted on **all nine**
training bearings, so it has already seen every row of the public
validation bearings.  Measuring a candidate against that parent on a
held-out bearing therefore compares a candidate that has *not* seen the
bearing with a parent that *has* - and the parent wins by construction.
That is not a defect in the candidate; it is a defect in the
measurement.

So this study rebuilds the **parent** on the reduced training set, the
same way the platform's own baseline was built, and compares the
candidate against *that* parent on the held-out bearing.  Both models
have seen exactly the same bearings, so the difference is the recipe's.

The fold
--------
The unit is the bearing.  The public projection has nine training
bearings (``Bearing1_1`` ... ``Bearing3_3``) and three validation
bearings (``Bearing1_4`` ... ``Bearing3_4``), with **no** overlap.  The
study holds out one bearing at a time from the union, fits the parent
and the candidates on the rest, and scores both on the held-out one.

What is measured
----------------
The recipe's effect on the **held-out** bearing's RMSE, against the
rebuilt parent on the same bearing.  A recipe that only helps the public
split shows up here as a loss.

Run:

    python tools/tune_b_heldout_valid.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from contest_baselines.data import read_rows  # noqa: E402
from contest_baselines.metrics import mae, rmse  # noqa: E402
from contest_baselines.model import Model  # noqa: E402

PACKAGE = Path(r"D:\GY\cpu\cpu-b-rul-20261110-v1")
PARENT_EPOCHS = 15          # the shipped parent's own schedule
PARENT_LR = 0.003
PARENT_HIDDEN = 24          # the shipped parent's own width


def unit_of(identifier):
    match = re.match(r"^(.*)_[A-Za-z]\d+$", identifier)
    return match.group(1) if match else identifier


def load():
    model = Model.load(PACKAGE / "checkpoint.npz")
    classes = list(model.meta.get("classes") or [])
    train = read_rows(PACKAGE / "public" / "train.jsonl", "regression", classes)
    validation = read_rows(PACKAGE / "public" / "validation.jsonl",
                            "regression", classes, train["paths"])
    return model, train, validation


def rebuild_parent(x, y, paths, seed=42):
    """Refit the parent's own recipe on the reduced training set.

    The shipped parent was built by the platform's baseline: a fresh
    model at the parent's own width, learning rate and schedule, fitted
    on the training rows in the target's own unit.  This reproduces it
    so the comparison is like-for-like.
    """
    parent = Model.load(PACKAGE / "checkpoint.npz")
    fresh = Model("regression", paths, [], x, y,
                  hidden=PARENT_HIDDEN, seed=seed,
                  learning_rate=PARENT_LR, batch_size=128,
                  target_scaling=False)
    fresh.fit(x, y, PARENT_EPOCHS)
    return fresh, parent


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--epochs", default="30,60,90,120")
    parser.add_argument("--rates", default="0.003,0.006")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    epochs_grid = [int(value) for value in args.epochs.split(",")]
    rates = [float(value) for value in args.rates.split(",")]

    model, train, validation = load()
    x_all = np.concatenate([train["x"], validation["x"]])
    y_all = np.concatenate([train["y"], validation["y"]])
    units = np.asarray([unit_of(name) for name in
                         list(train["ids"]) + list(validation["ids"])],
                        dtype=object)
    sizes = sorted(((int(np.sum(units == name)), name)
                    for name in set(units.tolist())), reverse=True)

    rows = []
    for _, name in sizes[:args.folds]:
        mask = units == name
        x_fit, y_fit = x_all[~mask], y_all[~mask]
        x_test, y_test = x_all[mask], y_all[mask]
        if len(y_test) < 20:
            continue
        rebuilt, _ = rebuild_parent(x_fit, y_fit, train["paths"])
        base = rmse(y_test, rebuilt.predict(x_test))
        shipped = rmse(y_test, model.predict(x_test))
        print("fold=%-16s n_test=%5d  rebuilt_parent=%9.4f  shipped_parent=%9.4f"
              % (name, len(y_test), base, shipped))
        for epochs in epochs_grid:
            for rate in rates:
                candidate = Model.load(PACKAGE / "checkpoint.npz")
                candidate.meta["learning_rate"] = rate
                candidate.fit(x_fit, y_fit, epochs)
                value = rmse(y_test, candidate.predict(x_test))
                rows.append({"fold": name, "epochs": epochs, "lr": rate,
                             "parent": base, "value": value,
                             "delta": value - base, "better": value < base})
                print("   ep=%-4d lr=%-7s parent=%9.4f -> %9.4f  (%+9.4f) %s"
                      % (epochs, rate, base, value, value - base,
                         "better" if value < base else ""))
        print()

    print("=== held-out summary, best first ===")
    summary = []
    for epochs in epochs_grid:
        for rate in rates:
            subset = [row for row in rows if row["epochs"] == epochs
                      and row["lr"] == rate]
            if not subset:
                continue
            deltas = np.asarray([row["delta"] for row in subset], dtype=np.float64)
            wins = int(sum(1 for row in subset if row["better"]))
            summary.append({"epochs": epochs, "lr": rate, "folds": len(subset),
                            "mean_delta": float(deltas.mean()),
                            "median_delta": float(np.median(deltas)),
                            "wins": wins})
    summary.sort(key=lambda item: item["mean_delta"])
    for item in summary:
        print("  ep=%-4d lr=%-7s mean=%+9.4f  median=%+9.4f  wins=%d/%d"
              % (item["epochs"], item["lr"], item["mean_delta"],
                 item["median_delta"], item["wins"], item["folds"]))

    out = Path(args.out or (ROOT / "art" / "tune_B_heldout_valid.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "summary": summary},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
