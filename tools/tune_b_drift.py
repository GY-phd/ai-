# -*- coding: utf-8 -*-
"""Profile B, measured on the bearings the parent has **never seen**.

The protocol mirrors ``tools/tune_a_drift.py``:

* the **parent** is the official checkpoint, fitted by the reference
  implementation on the nine training bearings, and it is not retrained;
* the **candidate** is that parent continued by the harness's own
  ``prepare()`` recipe for the hypothesis under test, at the budget
  ``epoch_budget()`` gives it;
* both are scored on the **same** held-out rows.

Profile B's public split already isolates the bearings by time order -
training is bearings ``1_1``-``3_3`` and validation is the three
``*_4`` bearings, which are **unseen bearings**.  So the platform's own
validation set is already the leave-one-bearing-out projection, and
this study measures against it.

The second projection is the **per-bearing** breakdown, because a
recipe can win on average while losing badly on the one bearing that
dominates the rows (``Bearing3_4`` holds 1 515 of the 1 679 validation
rows).  A recipe that wins the mean by winning the small bearings and
losing the large one is not an improvement.

Run:

    python tools/tune_b_drift.py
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

from contest_baselines.adapters.profile_b import BearingAdapter  # noqa: E402
from contest_baselines.data import read_rows  # noqa: E402
from contest_baselines.metrics import rmse  # noqa: E402
from contest_baselines.model import Model  # noqa: E402
from contest_baselines.strategies import epoch_budget, prepare  # noqa: E402

PACKAGE = Path(r"D:\GY\cpu\cpu-b-rul-20261110-v1")
ADAPTER = BearingAdapter()


def load_split(path):
    """Read a platform JSONL split with the project's own reader.

    The reference loader's feature order is the one that matters, so the
    split is read through ``contest_baselines.data.read_rows`` rather
    than by hand - the same code the round controller uses.
    """
    rows = read_rows(path, "regression")
    return rows["ids"], rows["x"], rows["y"]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", default="5,10,15,20,30,45,60,90,120")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    epochs_grid = [int(value) for value in args.epochs.split(",")]

    parent_path = PACKAGE / "checkpoint.npz"
    train_ids, train_x, train_y = load_split(PACKAGE / "public" / "train.jsonl")
    val_ids, val_x, val_y = load_split(PACKAGE / "public" / "validation.jsonl")
    print("train rows: %d   validation rows: %d" % (len(train_y), len(val_y)))

    train = {"x": train_x, "y": train_y, "ids": train_ids}
    units = ADAPTER.groups(val_ids)
    unique = sorted(set(units))
    print("validation bearings: %s" % ", ".join(unique))

    def score(model, mask=None):
        if mask is None:
            return rmse(val_y, model.predict(val_x))
        return rmse(val_y[mask], model.predict(val_x[mask]))

    parent = Model.load(parent_path)
    base_total = score(parent)
    base_each = {name: score(parent, units == name) for name in unique}
    print("parent  total RMSE=%.4f   %s"
          % (base_total,
             "  ".join("%s=%.4f" % (name.split("_")[-1], value)
                       for name, value in base_each.items())))

    rows = []
    for hypothesis in ADAPTER.hypotheses():
        key = hypothesis.key
        print("\n=== %s ===" % key)
        for epochs in epochs_grid:
            model = Model.load(parent_path)
            seed = int(model.meta.get("seed", 42))
            try:
                x, y, changed = prepare(hypothesis, model, train, "B", seed,
                                        adapter=ADAPTER)
                model.fit(x, y, epochs,
                          sample_weight=getattr(model, "sample_weight", None))
            except Exception as error:  # noqa: BLE001
                print("  ep=%-4d FAILED: %s" % (epochs, error))
                continue
            total = score(model)
            each = {name: score(model, units == name) for name in unique}
            record = {"hypothesis": key, "epochs": epochs,
                      "parent_rmse": base_total, "rmse": total,
                      "delta": total - base_total,
                      "per_bearing": {name: each[name] - base_each[name]
                                      for name in unique}}
            rows.append(record)
            print("  ep=%-4d total=%+.4f (%.4f)   %s"
                  % (epochs, total - base_total, total,
                     "  ".join("%s=%+.1f" % (name.split("_")[-1],
                                             record["per_bearing"][name])
                               for name in unique)))

    print("\n=== ranking by total RMSE (lower is better) ===")
    ranked = sorted(rows, key=lambda item: item["delta"])
    for item in ranked[:15]:
        print("  %-40s ep=%-4d delta=%+.4f" % (item["hypothesis"],
                                               item["epochs"], item["delta"]))

    out = Path(args.out or (ROOT / "art" / "tune_B_drift.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"base_total": base_total,
                               "base_per_bearing": base_each,
                               "rows": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
