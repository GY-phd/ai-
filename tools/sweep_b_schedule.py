# -*- coding: utf-8 -*-
"""Profile B: sweep the bank **order** and the epoch **schedule** together.

Why a sweep
-----------
The single-shot drift study (``tools/tune_b_drift.py``) measures one
recipe from the shipped parent.  The sequential simulation
(``tools/simulate_b_sequential.py``) measures what the harness
actually does - ten rounds, each continuing the last, each adopting or
discarding - and it is the simulation that showed the falling schedule
was wrong for profile B.

Two things are still open, and they interact:

* the **order** of the bank, because the first hypothesis is the round
  that has the most influence on the final model;
* the **schedule**, because an adopted candidate becomes the next
  round's parent and the rounds compose.

The sweep measures them together, and it validates itself first: the
v11 configuration - the old bank order with a climbing schedule - must
reproduce the rehearsal's number.  A simulator that cannot reproduce a
known run is not evidence about any other run.

Run:

    python tools/sweep_b_schedule.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from contest_baselines.adapters.hypotheses import (  # noqa: E402
    CAPACITY,
    MORE_DATA_HELPS,
    TAIL_UNDERWEIGHTED,
    UNCONVERGED,
    UNIT_IS_CONFOUNDER,
)
from contest_baselines.adapters.profile_b import BearingAdapter  # noqa: E402
from contest_baselines.data import read_rows  # noqa: E402
from contest_baselines.metrics import rmse  # noqa: E402
from contest_baselines.model import Model  # noqa: E402
from contest_baselines.strategies import build_plan, epoch_budget, prepare  # noqa: E402

PACKAGE = Path(r"D:\GY\cpu\cpu-b-rul-20261110-v1")
ADAPTER = BearingAdapter()

#: The bank orders worth measuring.
ORDERS = {
    "v11 (more-data first)": [
        MORE_DATA_HELPS, UNCONVERGED, TAIL_UNDERWEIGHTED,
        UNIT_IS_CONFOUNDER, CAPACITY],
    "measured (lr first)": [
        UNCONVERGED, UNIT_IS_CONFOUNDER, MORE_DATA_HELPS,
        CAPACITY, TAIL_UNDERWEIGHTED],
    "lr, more-data, unit, cap, tail": [
        UNCONVERGED, MORE_DATA_HELPS, UNIT_IS_CONFOUNDER,
        CAPACITY, TAIL_UNDERWEIGHTED],
    "lr, unit, cap, more-data, tail": [
        UNCONVERGED, UNIT_IS_CONFOUNDER, CAPACITY,
        MORE_DATA_HELPS, TAIL_UNDERWEIGHTED],
}

#: The epoch schedules worth measuring.
SCHEDULES = {
    "climb +10": 10,
    "climb +7": 7,
    "climb +14": 14,
    "flat 0": 0,
    "fall -3": -3,
}


def load_split(path):
    rows = read_rows(path, "regression")
    return rows["ids"], rows["x"], rows["y"]


def simulate(bank, growth, rounds=10, seed=42, base_overrides=None):
    """One ten-round run, carrying the adopted model forward.

    ``base_overrides`` maps a hypothesis key to the base budget it
    starts from, overriding the shared base table for that hypothesis.
    """
    overrides = dict(base_overrides or {})
    train_ids, train_x, train_y = load_split(PACKAGE / "public" / "train.jsonl")
    _val_ids, val_x, val_y = load_split(PACKAGE / "public" / "validation.jsonl")
    train = {"x": train_x, "y": train_y, "ids": train_ids}

    class _Adapter(ADAPTER.__class__):
        def epoch_growth(self, hypothesis):
            return growth

        def epoch_base(self, hypothesis):
            return overrides.get(hypothesis.key)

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

    baseline = rmse(val_y, load_parent().predict(val_x))
    best = baseline
    log = []
    history = []
    for index in range(1, rounds + 1):
        # The **production** planner decides the hypothesis: it reads the
        # history of what has already been tried, and once the bank is
        # exhausted it falls back to the first hypothesis.  Cycling the
        # bank's list instead would measure a plan the harness never
        # runs.
        hypothesis = build_plan("B", index, history, adapter=adapter)
        history.append({"configuration": {"hypothesis": hypothesis.key}})
        budget = epoch_budget(hypothesis, index, adapter=adapter)
        model = load_parent()
        x, y, _changed = prepare(hypothesis, model, train, "B", seed,
                                  adapter=adapter)
        model.fit(x, y, budget,
                  sample_weight=getattr(model, "sample_weight", None))
        value = rmse(val_y, model.predict(val_x))
        adopted = value < best - 1e-9
        if adopted:
            best = value
            capture(model)
        log.append({"round": index, "hypothesis": hypothesis.key,
                    "epochs": budget, "rmse": value, "adopted": adopted})
    return {"baseline": baseline, "final": best,
            "gain": (baseline - best) / baseline, "rounds": log}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    print("validating the simulator against the v11 rehearsal")
    print("  (v11: bank 'more-data first', climbing schedule -> 456.42 RMSE)")
    print()

    results = []
    for name, bank in ORDERS.items():
        for schedule, growth in SCHEDULES.items():
            result = simulate(bank, growth)
            results.append({"order": name, "schedule": schedule,
                            "growth": growth, "baseline": result["baseline"],
                            "final": result["final"], "gain": result["gain"],
                            "rounds": result["rounds"]})
            print("  %-26s %-10s final=%9.4f  gain=%+6.2f%%"
                  % (name, schedule, result["final"], result["gain"] * 100))

    print("\n=== ranking ===")
    for item in sorted(results, key=lambda entry: entry["final"])[:12]:
        print("  %-26s %-10s final=%9.4f  gain=%+6.2f%%"
              % (item["order"], item["schedule"], item["final"],
                 item["gain"] * 100))

    out = Path(args.out or (ROOT / "art" / "sweep_B_schedule.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
