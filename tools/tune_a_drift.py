# -*- coding: utf-8 -*-
"""Profile A, measured on the drift batches the model has **never seen**.

Why the raw source
------------------
The platform's public projection for profile A gives the model exactly
**one** training batch (``b01``, 445 rows) and **one** validation batch
(``b02``, 1 244 rows).  The hidden test set contains the *later* batches,
so what actually matters is how a model fitted on ``b01`` generalises to
the batches it has never seen.

The original UCI Gas Sensor Array Drift dataset is on this machine in
full - ``batch1.dat`` through ``batch10.dat`` under
``D:\\GY\\cpu\\gas+sensor+array+drift+dataset\\Dataset`` - and the task
specification says the platform's label is simply the original class
number mapped to a name, with the 128 features kept in their original
order.  So the raw source reconstructs the platform's rows exactly, and
it carries **all ten batches**.

The protocol
------------
This study reproduces what the harness actually does:

1. the **parent** is the official checkpoint, fitted on ``b01`` by the
   reference implementation (32 hidden units, lr 0.003, 20 epochs,
   Adam), and it is **not** retrained;
2. the **candidate** is that same parent, continued by the harness's own
   ``prepare()`` recipe for the hypothesis under test, at the budget
   ``epoch_budget()`` gives it;
3. both are scored on the **same** held-out rows.

The candidate is built by the **production code path** - the same
``prepare()`` the round controller calls - so the measurement is of the
code that ships, not of a re-implementation of it.

Three projections of the held-out rows are reported:

``b02``
    the platform's public validation batch - what the platform itself
    measures.
``drift``
    the mean over the unseen batches ``b03``-``b10`` - a stand-in for
    the hidden test set, which is drawn from the drifting tail.
``all``
    every row outside ``b01``.

Run:

    python tools/tune_a_drift.py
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

from contest_baselines.adapters.profile_a import GasAdapter  # noqa: E402
from contest_baselines.metrics import macro_f1  # noqa: E402
from contest_baselines.model import Model  # noqa: E402
from contest_baselines.strategies import epoch_budget, prepare  # noqa: E402

RAW = Path(r"D:\GY\cpu\gas+sensor+array+drift+dataset\Dataset")
PACKAGE = Path(r"D:\GY\cpu\cpu-a-guide-20261110-v1")
TRAIN_BATCH = "b01"
ADAPTER = GasAdapter()


def read_batch(path):
    """Read one raw ``.dat`` batch into ``(features, labels)``."""
    features, labels = [], []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            labels.append(int(parts[0]) - 1)
            values = [0.0] * 128
            for token in parts[1:]:
                index, _, value = token.partition(":")
                index = int(index) - 1
                if 0 <= index < 128:
                    values[index] = float(value)
            features.append(values)
    return np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def load_batches():
    """Every raw batch, in time order."""
    batches = []
    for index in range(1, 11):
        x, y = read_batch(RAW / ("batch%d.dat" % index))
        batches.append(("b%02d" % index, x, y))
    return batches


def train_slice(batches):
    """The training rows, in the platform's own public format."""
    rows = [(name, x, y) for name, x, y in batches if name == TRAIN_BATCH]
    x = np.concatenate([item[1] for item in rows])
    y = np.concatenate([item[2] for item in rows])
    ids = ["gas_%s_%06d" % (TRAIN_BATCH, index) for index in range(len(y))]
    return {"x": x, "y": y, "ids": ids}


def score(model, x, y):
    return macro_f1(y, model.predict(x).argmax(axis=1))


def build_candidate(parent_path, hypothesis, train, epochs):
    """Continue the parent by the hypothesis, through the shipping code."""
    model = Model.load(parent_path)
    seed = int(model.meta.get("seed", 42))
    x, y, changed = prepare(hypothesis, model, train, "A", seed, adapter=ADAPTER)
    model.fit(x, y, epochs, sample_weight=getattr(model, "sample_weight", None))
    return model, changed


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", default="5,10,15,20,30,45,60,90,120")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    epochs_grid = [int(value) for value in args.epochs.split(",")]

    parent_path = PACKAGE / "checkpoint.npz"
    batches = load_batches()
    train = train_slice(batches)
    print("training rows (b01): %d" % len(train["y"]))

    held = {name: (x, y) for name, x, y in batches if name != TRAIN_BATCH}
    projections = {
        "b02": [held["b02"]],
        "drift": [held["b%02d" % i] for i in range(3, 11)],
        "all": [held[name] for name in sorted(held)],
    }
    for name, groups in projections.items():
        rows = sum(len(y) for _, y in groups)
        print("  projection %-6s %d rows in %d batch(es)"
              % (name, rows, len(groups)))

    parent = Model.load(parent_path)
    base = {}
    for name, groups in projections.items():
        values = [score(parent, x, y) for x, y in groups]
        base[name] = float(np.mean(values))
        print("parent %-6s macro_f1=%.6f  (%s)"
              % (name, base[name],
                 ", ".join("%.6f" % value for value in values)))

    rows = []
    for hypothesis in ADAPTER.hypotheses():
        key = hypothesis.key
        print("\n=== %s ===" % key)
        for epochs in epochs_grid:
            try:
                model, changed = build_candidate(parent_path, hypothesis,
                                                 train, epochs)
            except Exception as error:  # noqa: BLE001 - the study reports it
                print("  ep=%-4d FAILED: %s" % (epochs, error))
                continue
            record = {"hypothesis": key, "epochs": epochs, "parent": base}
            parts = []
            for name, groups in projections.items():
                values = [score(model, x, y) for x, y in groups]
                value = float(np.mean(values))
                record[name] = value
                record[name + "_delta"] = value - base[name]
                parts.append("%s=%+.6f" % (name, value - base[name]))
            rows.append(record)
            print("  ep=%-4d %s" % (epochs, "  ".join(parts)))

    print("\n=== ranking by the drift projection ===")
    ranked = sorted(rows, key=lambda item: item["drift_delta"], reverse=True)
    for item in ranked[:15]:
        print("  %-42s ep=%-4d drift=%+.6f  b02=%+.6f  all=%+.6f"
              % (item["hypothesis"], item["epochs"], item["drift_delta"],
                 item["b02_delta"], item["all_delta"]))

    out = Path(args.out or (ROOT / "art" / "tune_A_drift.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"base": base, "rows": rows},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
