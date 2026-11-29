# -*- coding: utf-8 -*-
"""Profile A, simulated **sequentially** - the way the harness actually runs.

Why this exists
---------------
The single-shot drift study (``tools/tune_a_drift.py``) continued the
*shipped* parent by one recipe and scored it.  That is the right
measurement for **round 1**, but the harness does not do that for ten
rounds: when a candidate is adopted it **becomes the next round's
parent**, so the rounds compose.

The protocol
------------
Each round:

1. the parent is the currently selected model;
2. the hypothesis is chosen by the **production planner**
   (``strategies.build_plan``), which reads the history of what has
   already been tried - not by cycling the bank's list;
3. the candidate is the parent continued by the hypothesis's recipe for
   that round's budget, through the production ``prepare()``;
4. the candidate is scored on the platform's public validation split
   (``b02``), which is what the harness's own decision uses;
5. the candidate is adopted if it improves, and then **becomes the next
   round's parent**.

Two projections are reported for the final model:

``b02``
    the platform's public validation batch - what the decision sees.
``drift``
    the mean over batches ``b03``-``b10``, which the parent has never
    seen and which is where the hidden test set lives.  This is the
    number the run is actually judged on, so a schedule that wins
    ``b02`` while losing ``drift`` is a trap.

**The planner is the production one on purpose.**  An earlier version of
this script cycled the bank's list, which is *not* what the harness
does: once the bank is exhausted, ``build_plan`` falls back to the
first hypothesis, so the last rounds repeat the round-one recipe.  A
schedule measured against the wrong plan is a schedule measured against
the wrong question.

Run:

    python tools/simulate_a_sequential.py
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

from contest_baselines.adapters.hypotheses import (  # noqa: E402
    BATCH_MIXING_SCALES,
    CAPACITY,
    MORE_DATA_HELPS,
    RARE_CLASS_NEEDS_THE_LOSS,
    RARE_CLASS_UNDERWEIGHTED,
    SCALE_SWAMPING_SIGNAL,
    UNCONVERGED,
)
from contest_baselines.adapters.profile_a import GasAdapter  # noqa: E402
from contest_baselines.metrics import macro_f1  # noqa: E402
from contest_baselines.model import Model  # noqa: E402
from contest_baselines.strategies import build_plan, epoch_budget, prepare  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_a_drift import PACKAGE, load_batches, train_slice  # noqa: E402

ADAPTER = GasAdapter()

ORDERS = {
    "v11 (more-data first)": [
        MORE_DATA_HELPS, UNCONVERGED, SCALE_SWAMPING_SIGNAL,
        RARE_CLASS_NEEDS_THE_LOSS, CAPACITY, RARE_CLASS_UNDERWEIGHTED,
        BATCH_MIXING_SCALES],
    "measured (slog first)": [
        SCALE_SWAMPING_SIGNAL, MORE_DATA_HELPS, UNCONVERGED,
        RARE_CLASS_NEEDS_THE_LOSS, CAPACITY, RARE_CLASS_UNDERWEIGHTED,
        BATCH_MIXING_SCALES],
}

SCHEDULES = {
    "climb +10": 10,
    "climb +7": 7,
    "flat 0": 0,
    "fall -3": -3,
}


def score(model, x, y):
    return macro_f1(y, model.predict(x).argmax(axis=1))


def simulate(bank, growth, slog_base, rounds=10, seed=42):
    """One ten-round run, carrying the adopted model forward."""
    batches = load_batches()
    train = train_slice(batches)
    held = {name: (x, y) for name, x, y in batches if name != "b01"}
    b02 = held["b02"]
    drift = [held["b%02d" % i] for i in range(3, 11)]

    class _Adapter(ADAPTER.__class__):
        def epoch_growth(self, hypothesis):
            return growth

        def epoch_base(self, hypothesis):
            if hypothesis.key == "the-scale-is-swamping-the-signal":
                return slog_base
            return None

        def hypotheses(self):
            return list(bank)

    adapter = _Adapter()
    state = {"params": None, "meta": None, "mean": None, "scale": None,
             "first": None, "second": None}

    def load_parent():
        model = Model.load(PACKAGE / "checkpoint.npz")
        if state["params"] is not None:
            model.params = {k: v.copy() for k, v in state["params"].items()}
            model.meta = dict(state["meta"])
            model.mean = state["mean"].copy()
            model.scale = state["scale"].copy()
            model.first = {k: v.copy() for k, v in state["first"].items()}
            model.second = {k: v.copy() for k, v in state["second"].items()}
        return model

    def capture(model):
        state["params"] = {k: v.copy() for k, v in model.params.items()}
        state["meta"] = dict(model.meta)
        state["mean"] = model.mean.copy()
        state["scale"] = model.scale.copy()
        state["first"] = {k: v.copy() for k, v in model.first.items()}
        state["second"] = {k: v.copy() for k, v in model.second.items()}

    base_b02 = score(load_parent(), *b02)
    base_drift = float(np.mean([score(load_parent(), x, y) for x, y in drift]))
    best = base_b02
    log = []
    history = []
    for index in range(1, rounds + 1):
        hypothesis = build_plan("A", index, history, adapter=adapter)
        history.append({"configuration": {"hypothesis": hypothesis.key}})
        budget = epoch_budget(hypothesis, index, adapter=adapter)
        model = load_parent()
        x, y, _changed = prepare(hypothesis, model, train, "A", seed,
                                  adapter=adapter)
        model.fit(x, y, budget,
                  sample_weight=getattr(model, "sample_weight", None))
        value = score(model, *b02)
        adopted = value > best + 1e-12
        if adopted:
            best = value
            capture(model)
        log.append({"round": index, "hypothesis": hypothesis.key,
                    "epochs": budget, "b02": value, "adopted": adopted})
    final = load_parent()
    final_drift = float(np.mean([score(final, x, y) for x, y in drift]))
    return {"base_b02": base_b02, "base_drift": base_drift,
            "final_b02": best, "final_drift": final_drift,
            "b02_gain": (best - base_b02) / max(base_b02, 1e-9),
            "drift_gain": (final_drift - base_drift) / max(base_drift, 1e-9),
            "rounds": log}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--slog-base", default="90")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    slog_base = int(args.slog_base)

    results = []
    for name, bank in ORDERS.items():
        for schedule, growth in SCHEDULES.items():
            result = simulate(bank, growth, slog_base)
            results.append({"order": name, "schedule": schedule,
                            "growth": growth, "slog_base": slog_base,
                            "base_b02": result["base_b02"],
                            "base_drift": result["base_drift"],
                            "final_b02": result["final_b02"],
                            "final_drift": result["final_drift"],
                            "b02_gain": result["b02_gain"],
                            "drift_gain": result["drift_gain"],
                            "rounds": result["rounds"]})
            print("  %-22s %-10s b02=%.4f (%+.2f%%)  drift=%.4f (%+.2f%%)"
                  % (name, schedule, result["final_b02"],
                     result["b02_gain"] * 100, result["final_drift"],
                     result["drift_gain"] * 100))

    print("\n=== ranking by the drift projection (what the hidden set rewards) ===")
    for item in sorted(results, key=lambda entry: entry["final_drift"]):
        print("  %-22s %-10s drift=%.4f (%+.2f%%)   b02=%.4f (%+.2f%%)"
              % (item["order"], item["schedule"], item["final_drift"],
                 item["drift_gain"] * 100, item["final_b02"],
                 item["b02_gain"] * 100))

    out = Path(args.out or (ROOT / "art" / "simulate_A_sequential.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
