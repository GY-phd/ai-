# -*- coding: utf-8 -*-
"""Diagnose profile A's generalisation gap, and measure the fix.

The gap
-------
The platform's 2026-11-29 trial run (trial ``企-1``, run
``85e321988d2c8fb963d7e591d63558c8``) finished profile A with a public
Macro-F1 of 0.9867 and a **hidden** Macro-F1 of 0.8757 - a gap of
0.111.  The loop had the last nine rounds to close it and did not, because
every round trained on the same 445 rows and every round was scored on
the same 1 244 rows.

Why the gap is there
--------------------
The public projection puts **one** batch in the training set and **one**
batch in the validation set:

* ``train.jsonl``      - batch ``b01`` only, 445 rows
* ``validation.jsonl`` - batch ``b02`` only, 1 244 rows

The array **ages** between the batches, so b02 is a different sensor
operating point, not a bigger sample of the same one.  And the class
mix is different too:

====================  ======  ======
class                b01     b02
====================  ======  ======
Ethanol                90     164
Ethylene               98     334
Ammonia                83     100
Acetaldehyde           30     109
Acetone                70     532
Toluene                74       5
====================  ======  ======

``Toluene`` is **5 rows** in the validation batch against **74** in
training, and ``Acetone`` is **532** against 70.  A model fitted on b01
therefore has to carry a class prior it cannot see.  That is the
structural reason the Macro-F1 on b02 is far below the Macro-F1 on b01
itself, and it is why the epoch curve **falls** as the epochs rise: more
training on b01 sharpens the model's fit to b01's own class mix.

The measurement
---------------
This script measures the gap on the data that is available, and tests
the two candidate fixes:

* ``slog`` - the sign-preserving log1p of every column.  The array's
  columns span five orders of magnitude (eight of the 128 hold 99 % of
  the variance), so the distance the network measures is dominated by a
  handful of huge columns, and the class information in the rest is
  drowned out.  The transform is **value-level**: the same 128 columns
  come out with different values, so the feature schema - which the
  platform's prediction request carries - is untouched.
* class balancing - the loss weight that makes every class contribute
  the same total mass, so the class prior is not baked into the fit.

Both are measured **leave-one-batch-out**, so the number reported is the
effect on a batch the model never trained on - the shape of generalisation
the hidden pack asks for.

Run:

    python tools/diagnose_a_gap.py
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

from contest_baselines.data import read_rows  # noqa: E402
from contest_baselines.metrics import macro_f1  # noqa: E402
from contest_baselines.model import Model  # noqa: E402

PACKAGE = Path(r"D:\GY\cpu\cpu-a-guide-20261110-v1")


def load():
    model = Model.load(PACKAGE / "checkpoint.npz")
    classes = list(model.meta.get("classes") or [])
    train = read_rows(PACKAGE / "public" / "train.jsonl", "classification", classes)
    validation = read_rows(PACKAGE / "public" / "validation.jsonl",
                            "classification", classes, train["paths"])
    return model, classes, train, validation


def per_class_f1(y_true, y_pred, classes):
    out = {}
    for index, name in enumerate(classes):
        actual = y_true == index
        predicted = y_pred == index
        tp = float(np.sum(actual & predicted))
        fp = float(np.sum(~actual & predicted))
        fn = float(np.sum(actual & ~predicted))
        denominator = 2.0 * tp + fp + fn
        out[name] = 0.0 if denominator == 0 else 2.0 * tp / denominator
    return out


def _class_weight(y, classes):
    counts = np.bincount(np.asarray(y), minlength=len(classes)).astype(np.float64)
    counts[counts < 1] = 1.0
    return counts.max() / counts


def run(epochs_grid, rates, use_transform, use_class_weight, folds):
    model, classes, train, validation = load()
    x_all = np.concatenate([train["x"], validation["x"]])
    y_all = np.concatenate([train["y"], validation["y"]])
    ids = list(train["ids"]) + list(validation["ids"])
    batches = np.asarray([name.split("_")[1] if "_" in name else name
                          for name in ids], dtype=object)
    rows = []
    for name in folds:
        mask = batches == name
        if int(np.sum(mask)) < 20:
            continue
        x_fit, y_fit = x_all[~mask], y_all[~mask]
        x_test, y_test = x_all[mask], y_all[mask]
        for epochs in epochs_grid:
            for rate in rates:
                candidate = Model.load(PACKAGE / "checkpoint.npz")
                if rate is not None:
                    candidate.meta["learning_rate"] = rate
                if use_transform:
                    candidate.set_feature_transform("slog", x_fit)
                if use_class_weight:
                    candidate.meta["class_weight"] = [
                        float(value) for value in _class_weight(y_fit, classes)]
                candidate.fit(x_fit, y_fit, epochs)
                predicted = candidate.predict(x_test).argmax(axis=1)
                value = macro_f1(y_test, predicted)
                rows.append({"fold": name, "epochs": epochs, "lr": rate,
                             "transform": use_transform,
                             "class_weight": use_class_weight,
                             "macro_f1": value})
                print("  fold=%-6s ep=%-4d lr=%-7s slog=%-5s cw=%-5s  macro_f1=%.6f"
                      % (name, epochs, rate, use_transform, use_class_weight, value))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", default="b02,b01")
    args = parser.parse_args(argv)
    folds = [item.strip() for item in args.folds.split(",") if item.strip()]

    model, classes, train, validation = load()
    x_all = np.concatenate([train["x"], validation["x"]])
    y_all = np.concatenate([train["y"], validation["y"]])
    ids = list(train["ids"]) + list(validation["ids"])
    batches = np.asarray([name.split("_")[1] for name in ids], dtype=object)

    print("=== the parent, measured per batch ===")
    parent_f1 = {}
    for name in sorted(set(batches.tolist())):
        mask = batches == name
        predicted = model.predict(x_all[mask]).argmax(axis=1)
        parent_f1[name] = macro_f1(y_all[mask], predicted)
        print("  batch %s: n=%4d macro_f1=%.6f  per-class=%s"
              % (name, int(np.sum(mask)), parent_f1[name],
                 {k: round(v, 4) for k, v in
                  per_class_f1(y_all[mask], predicted, classes).items()}))

    print()
    print("=== recipes, leave-one-batch-out ===")
    report = {}
    variants = [
        ("plain", False, False),
        ("slog", True, False),
        ("class_weight", False, True),
        ("slog+class_weight", True, True),
    ]
    for label, transform, class_weight in variants:
        rows = run((30, 60, 120), (None,), transform, class_weight, folds)
        report[label] = rows

    print()
    print("=== summary (mean macro_f1 over the held-out folds) ===")
    for label, rows in report.items():
        for epochs in (30, 60, 120):
            subset = [row["macro_f1"] for row in rows if row["epochs"] == epochs]
            if subset:
                print("  %-20s ep=%-4d mean=%.6f  (parent %.6f)"
                      % (label, epochs, float(np.mean(subset)),
                         float(np.mean([parent_f1[row["fold"]] for row in rows
                                        if row["epochs"] == epochs]))))

    out = ROOT / "art" / "diagnose_a_gap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"parent_f1": parent_f1, "variants": report},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
