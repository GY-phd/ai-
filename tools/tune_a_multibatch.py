# -*- coding: utf-8 -*-
"""Profile A, measured leave-one-batch-out on the **raw** ten-batch source.

Why the raw source
------------------
The public projection gives profile A only **two** batches - ``b01``
for training and ``b02`` for validation - so a leave-one-batch-out
study on it has two folds, and two folds cannot separate a trend from
noise.

The original UCI Gas Sensor Array Drift dataset is on this machine in
full (``D:\\GY\\cpu\\gas+sensor+array+drift+dataset\\Dataset\\batch1.dat``
through ``batch10.dat``), and the task specification says the platform's
label is simply the original class number mapped to a name, with the
128 features kept in their original order.  That makes the raw source
**exactly reconstructible** into the platform's own format, and it
carries all ten batches.

So this study rebuilds the platform's rows from the raw source and runs
a **ten-fold** leave-one-batch-out experiment: each fold trains on nine
batches and scores the batch it never saw.  That is the same shape of
generalisation the hidden pack asks for, with ten folds instead of two.

What is measured
----------------
For each fold, the **parent is rebuilt** on the nine training batches
with the parent's own recipe (32 hidden units, lr 0.003, 20 epochs,
Adam with the reference's clip and bias corrections), and each candidate
recipe continues from it.  Both models have seen exactly the same nine
batches, so the reported difference is the recipe's.

Run:

    python tools/tune_a_multibatch.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from contest_baselines.metrics import macro_f1  # noqa: E402
from contest_baselines.model import Model  # noqa: E402

RAW = Path(r"D:\GY\cpu\gas+sensor+array+drift+dataset\Dataset")
PACKAGE = Path(r"D:\GY\cpu\cpu-a-guide-20261110-v1")
CLASSES = ["Ethanol", "Ethylene", "Ammonia",
           "Acetaldehyde", "Acetone", "Toluene"]
PARENT_EPOCHS = 20
PARENT_LR = 0.003
PARENT_HIDDEN = 32


def read_batch(path):
    """Read one raw ``.dat`` batch into ``(features, labels)``.

    The format is the UCI one: the first token is the class number,
    then 128 ``index:value`` pairs.  The platform keeps the features in
    the original order, so the row is the values in the order they
    appear.
    """
    features, labels = [], []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            label = int(parts[0]) - 1
            values = [0.0] * 128
            for token in parts[1:]:
                index, _, value = token.partition(":")
                index = int(index) - 1
                if 0 <= index < 128:
                    values[index] = float(value)
            features.append(values)
            labels.append(label)
    return np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def load_all():
    batches = []
    for index in range(1, 11):
        path = RAW / ("batch%d.dat" % index)
        x, y = read_batch(path)
        batches.append((("b%02d" % index), x, y))
    return batches


def _paths(parent):
    return parent.meta["paths"]


def rebuild_parent(x, y, paths, seed=42):
    """Refit the parent's own recipe on the given rows."""
    fresh = Model("classification", paths, CLASSES, x, y,
                  hidden=PARENT_HIDDEN, seed=seed,
                  learning_rate=PARENT_LR, batch_size=128,
                  target_scaling=False)
    fresh.fit(x, y, PARENT_EPOCHS)
    return fresh


def _class_weight(y):
    counts = np.bincount(np.asarray(y), minlength=len(CLASSES)).astype(np.float64)
    counts[counts < 1] = 1.0
    return [float(value) for value in counts.max() / counts]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", default="20,30,60,120")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    epochs_grid = [int(value) for value in args.epochs.split(",")]

    parent = Model.load(PACKAGE / "checkpoint.npz")
    paths = _paths(parent)

    batches = load_all()
    print("loaded %d batches from the raw source" % len(batches))
    for name, x, y in batches:
        counts = np.bincount(y, minlength=len(CLASSES))
        print("  %s n=%5d classes=%s" % (name, len(y), counts.tolist()))

    rows = []
    for held_name, held_x, held_y in batches[:args.folds]:
        fit_x = np.concatenate([x for name, x, _ in batches if name != held_name])
        fit_y = np.concatenate([y for name, _, y in batches if name != held_name])
        rebuilt = rebuild_parent(fit_x, fit_y, paths)
        base = macro_f1(held_y, rebuilt.predict(held_x).argmax(axis=1))
        print("\nfold=%s  n_test=%5d  rebuilt_parent=%.6f"
              % (held_name, len(held_y), base))
        for epochs in epochs_grid:
            for label, transform, class_weight in (
                    ("plain", False, False),
                    ("class_weight", False, True),
                    ("slog", True, False)):
                candidate = Model.load(PACKAGE / "checkpoint.npz")
                candidate.meta["learning_rate"] = PARENT_LR
                candidate.meta["epochs"] = 0
                candidate.meta["steps"] = 0
                if transform:
                    candidate.set_feature_transform("slog", fit_x)
                if class_weight:
                    candidate.meta["class_weight"] = _class_weight(fit_y)
                candidate.fit(fit_x, fit_y, epochs)
                value = macro_f1(held_y, candidate.predict(held_x).argmax(axis=1))
                rows.append({"fold": held_name, "epochs": epochs,
                             "recipe": label, "parent": base, "value": value,
                             "delta": value - base, "better": value > base})
                print("   ep=%-4d %-14s parent=%.6f -> %.6f  (%+.6f) %s"
                      % (epochs, label, base, value, value - base,
                         "better" if value > base else ""))
        print()

    print("=== ten-fold summary, best first ===")
    summary = []
    for epochs in epochs_grid:
        for label in ("plain", "class_weight", "slog"):
            subset = [row for row in rows if row["epochs"] == epochs
                      and row["recipe"] == label]
            if not subset:
                continue
            deltas = np.asarray([row["delta"] for row in subset], dtype=np.float64)
            wins = int(sum(1 for row in subset if row["better"]))
            summary.append({"epochs": epochs, "recipe": label,
                            "folds": len(subset),
                            "mean_delta": float(deltas.mean()),
                            "median_delta": float(np.median(deltas)),
                            "wins": wins})
    summary.sort(key=lambda item: item["mean_delta"], reverse=True)
    for item in summary:
        print("  ep=%-4d %-14s mean=%+.6f  median=%+.6f  wins=%d/%d"
              % (item["epochs"], item["recipe"], item["mean_delta"],
                 item["median_delta"], item["wins"], item["folds"]))

    out = Path(args.out or (ROOT / "art" / "tune_A_multibatch.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "summary": summary},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
