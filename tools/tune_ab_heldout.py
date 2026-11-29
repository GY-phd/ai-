# -*- coding: utf-8 -*-
"""Tune profile A and profile B against a **held-out** split, not the public one.

Why this exists
---------------
The platform's public validation split is the number the loop selects on,
but it is also the number the loop **overfits**: the platform's own
2026-11-29 run reached a public Macro-F1 of 0.9867 on profile A and a
hidden Macro-F1 of 0.8757 - a gap of 0.111.  A lever that only helps the
public split is not a lever.

So this study measures every candidate recipe on data the recipe never
saw, in the same way the hidden pack is held out:

* **profile A** - the gas array is measured in ten batches and the array
  ages between them.  The public projection puts batch **b01** in the
  training set and batch **b02** in the validation set.  A **leave-one-
  batch-out** study holds out a batch the model never trained on, which
  is the same shape of generalisation the hidden pack asks for.
* **profile B** - the bearing is the unit.  A **leave-one-bearing-out**
  study holds out a bearing the model never trained on.

Every recipe is measured against the **parent** on the same held-out
split, so the reported number is the recipe's effect, not its level.

The recipes under test
----------------------
The platform run showed two things that the epoch table alone does not
explain:

* profile A's public Macro-F1 **falls** as the epochs rise (0.7192 at 30
  epochs, 0.6019 at 120) - more training on 445 rows overfits the
  training batches;
* profile B's RMSE is best at a **short** schedule with a **larger**
  learning rate (30 epochs at 0.003 gives 663.9, 90 epochs at 0.006
  gives 608.8).

So the study sweeps the schedule and the rate together, and reports the
held-out effect of each.

Run:

    python tools/tune_ab_heldout.py --profile A
    python tools/tune_ab_heldout.py --profile B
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
from contest_baselines.metrics import macro_f1, rmse  # noqa: E402
from contest_baselines.model import Model  # noqa: E402

PACKAGES = {
    "A": Path(r"D:\GY\cpu\cpu-a-guide-20261110-v1"),
    "B": Path(r"D:\GY\cpu\cpu-b-rul-20261110-v1"),
}


def _load(key):
    root = PACKAGES[key]
    model = Model.load(root / "checkpoint.npz")
    classes = list(model.meta.get("classes") or [])
    train = read_rows(root / "public" / "train.jsonl", model.meta["task"], classes)
    validation = read_rows(root / "public" / "validation.jsonl",
                            model.meta["task"], classes, train["paths"])
    return model, train, validation


def _unit_of(identifier):
    """The unit a row belongs to, using the platform's own rule."""
    import re
    match = re.match(r"^(.*)_[A-Za-z]\d+$", identifier)
    return match.group(1) if match else identifier


def _batch_of(identifier):
    """The measurement batch of a profile A row (``gas_b01_000001``)."""
    parts = identifier.split("_")
    if len(parts) >= 2 and parts[1].startswith("b"):
        return parts[1]
    return None


def _folds(key, train, validation, count):
    """The held-out splits: leave one unit out of the union."""
    if key == "A":
        # The unit is the measurement **batch**, so the held-out split is
        # the batch the model never saw.
        groups = [_batch_of(name) or name for name in train["ids"]]
        groups += [_batch_of(name) or name for name in validation["ids"]]
    else:
        groups = [_unit_of(name) for name in train["ids"]]
        groups += [_unit_of(name) for name in validation["ids"]]
    groups = np.asarray(groups, dtype=object)
    unique = sorted(set(groups.tolist()))
    # The folds are the units with the most rows, so each fold's test
    # split is big enough for the metric to mean something.
    sizes = [(int(np.sum(groups == name)), name) for name in unique]
    sizes.sort(reverse=True)
    return [(name, groups == name) for _, name in sizes[:count]]


def _score(key, model, x, y):
    if key == "A":
        predicted = model.predict(x).argmax(axis=1)
        return macro_f1(y, predicted)
    predicted = model.predict(x)
    return rmse(y, predicted)


def _better(key, candidate, incumbent):
    if key == "A":
        return candidate > incumbent
    return candidate < incumbent


def run(key, folds_count, recipes):
    model, train, validation = load_all(key)
    x_all = np.concatenate([train["x"], validation["x"]])
    y_all = np.concatenate([train["y"], validation["y"]])
    rows = []
    for name, mask in _folds(key, train, validation, folds_count):
        train_mask = ~mask
        x_fit, y_fit = x_all[train_mask], y_all[train_mask]
        x_test, y_test = x_all[mask], y_all[mask]
        if len(y_test) < 20:
            continue
        parent = Model.load(PACKAGES[key] / "checkpoint.npz")
        base = _score(key, parent, x_test, y_test)
        for label, epochs, rate in recipes:
            candidate = Model.load(PACKAGES[key] / "checkpoint.npz")
            if rate is not None:
                candidate.meta["learning_rate"] = rate
            candidate.fit(x_fit, y_fit, epochs)
            value = _score(key, candidate, x_test, y_test)
            rows.append({
                "fold": name, "recipe": label, "epochs": epochs, "lr": rate,
                "parent": base, "value": value,
                "delta": value - base,
                "better": _better(key, value, base),
            })
            print("  fold=%-14s %-22s parent=%9.4f -> %9.4f  (%+.4f) %s"
                  % (name, label, base, value, value - base,
                     "better" if _better(key, value, base) else ""))
    return rows


def load_all(key):
    return _load(key)


def summarise(key, rows, recipes):
    out = []
    for label, epochs, rate in recipes:
        subset = [row for row in rows if row["recipe"] == label]
        if not subset:
            continue
        deltas = np.asarray([row["delta"] for row in subset], dtype=np.float64)
        wins = int(sum(1 for row in subset if row["better"]))
        out.append({
            "recipe": label, "epochs": epochs, "lr": rate,
            "folds": len(subset),
            "mean_delta": float(deltas.mean()),
            "median_delta": float(np.median(deltas)),
            "wins": wins,
            "win_rate": wins / float(len(subset)),
        })
    out.sort(key=lambda item: item["mean_delta"],
             reverse=(key == "A"))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="A", choices=["A", "B"])
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    key = args.profile
    recipes = []
    for epochs in (30, 60, 90, 120):
        for rate in (None, 0.006):
            label = "ep%d@%s" % (epochs, "parent" if rate is None else rate)
            recipes.append((label, epochs, rate))

    print("[%s] leave-one-%s-out, %d folds"
          % (key, "batch" if key == "A" else "bearing", args.folds))
    rows = run(key, args.folds, recipes)
    table = summarise(key, rows, recipes)
    print()
    print("[%s] held-out effect, best first" % key)
    for item in table:
        print("  %-22s mean=%+9.4f  median=%+9.4f  wins=%d/%d"
              % (item["recipe"], item["mean_delta"], item["median_delta"],
                 item["wins"], item["folds"]))

    out = Path(args.out or (ROOT / "art" / ("tune_%s_heldout.json" % key)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"profile": key, "rows": rows, "summary": table},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
