# -*- coding: utf-8 -*-
"""The compliance checker must be able to fail.

A checker that only ever says PASS is worse than no checker, because it
looks like evidence.  So this test feeds the checker the artefacts it
inspects and takes them apart one at a time, and asserts that each
breakage is actually caught.

The five requirements are checked against real artefacts, so the tests
below work on **copies**: a temporary run directory and a temporary
delivery folder.  The checkers that read the repository (the image
archive, the manifest) are exercised by the round-trip tests instead,
because a missing archive would be a packaging error rather than a
detection failure.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECKER = ROOT / "tools" / "check_submission.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_submission", CHECKER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_submission"] = module
    spec.loader.exec_module(module)
    return module


CHECK = _load_checker()


def _ledger(**overrides):
    """One complete ledger record, as the rehearsal writes it."""
    record = {
        "id": "offline-C-round-1",
        "round_index": 1,
        "dataset_key": "C",
        "hypothesis": "the-degradation-is-relative",
        "hypothesis_claim": "the degradation is relative to the fleet",
        "change": '{"alpha": 0.3}',
        "falsifier": "the slope does not change the error",
        "adopted": True,
        "decision": "adopted",
        "reason": "the reading moved in the predicted direction",
        "epochs": 40,
        "learning_rate": 0.001,
        "batch_size": 512,
        "model_calls": 1,
        "validation_before": {"rmse": 52.8686},
        "validation_after": {"rmse": 51.5601},
        "selected_artifact_id": "offline-artifact-1",
        "model_call_ids": ["offline-call-1"],
    }
    record.update(overrides)
    return record


def _write_run(root: pathlib.Path, records, datasets=None):
    run = root / "run"
    run.mkdir(parents=True, exist_ok=True)
    with (run / "ledger.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"datasets": datasets or {}}
    (run / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return run


def _deployed(metric, baseline, deployed):
    return {"metric": metric, "baseline": baseline, "deployed": deployed,
            "relative_gain": (deployed - baseline) / baseline if baseline else 0.0,
            "adopted_rounds": 1, "total_rounds": 1}


# ---------------------------------------------------------------- unattended
def test_unattended_catches_a_round_without_a_budget():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_run(pathlib.Path(tmp), [_ledger(epochs=None)])
        result = CHECK.check_unattended(run)
        assert not result["ok"]
        assert any("epoch budget" in problem for problem in result["problems"])


def test_unattended_catches_a_round_without_a_model_call():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_run(pathlib.Path(tmp),
                         [_ledger(model_calls=0, model_call_ids=[])])
        result = CHECK.check_unattended(run)
        assert not result["ok"]
        assert any("model call" in problem for problem in result["problems"])


def test_unattended_passes_on_a_complete_round():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_run(pathlib.Path(tmp), [_ledger()])
        assert CHECK.check_unattended(run)["ok"]


# ------------------------------------------------------------ three records
def test_three_records_needs_three_complete_ones():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_run(pathlib.Path(tmp), [_ledger(), _ledger()])
        result = CHECK.check_three_records(run)
        assert not result["ok"]
        assert result["records"] == 2


def test_three_records_rejects_a_record_without_a_falsifier():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_run(pathlib.Path(tmp), [_ledger(falsifier="")])
        result = CHECK.check_three_records(run)
        assert not result["ok"]
        assert result["records"] == 0


def test_three_records_rejects_a_record_without_a_change():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_run(pathlib.Path(tmp), [_ledger(change="")])
        assert not CHECK.check_three_records(run)["ok"]


def test_three_records_accepts_three_complete_ones():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_run(pathlib.Path(tmp), [_ledger()] * 3)
        result = CHECK.check_three_records(run)
        assert result["ok"]
        assert result["records"] == 3


# ------------------------------------------------------- not below baseline
def test_baseline_check_catches_a_deployed_model_below_the_baseline():
    with tempfile.TemporaryDirectory() as tmp:
        datasets = {"C": {"deployed": _deployed("rmse", 52.8686, 56.25329)}}
        run = _write_run(pathlib.Path(tmp), [], datasets)
        result = CHECK.check_not_below_baseline(run)
        assert not result["ok"]
        assert any("not better than baseline" in p for p in result["problems"])


def test_baseline_check_accepts_a_deployed_model_above_the_baseline():
    with tempfile.TemporaryDirectory() as tmp:
        datasets = {"C": {"deployed": _deployed("rmse", 52.8686, 50.5075)}}
        run = _write_run(pathlib.Path(tmp), [], datasets)
        assert CHECK.check_not_below_baseline(run)["ok"]


def test_baseline_check_treats_macro_f1_as_higher_is_better():
    with tempfile.TemporaryDirectory() as tmp:
        worse = {"A": {"deployed": _deployed("macro_f1", 0.7140, 0.7000)}}
        better = {"A": {"deployed": _deployed("macro_f1", 0.7140, 0.7410)}}
        run = _write_run(pathlib.Path(tmp), [], worse)
        assert not CHECK.check_not_below_baseline(run)["ok"]
        run = _write_run(pathlib.Path(tmp), [], better)
        assert CHECK.check_not_below_baseline(run)["ok"]


# ------------------------------------------------------------ allowed data
def test_code_lines_blank_a_multi_line_docstring():
    """The scan must not read a docstring's text as code."""
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "sample.py"
        path.write_text(
            'def f():\n'
            '    """A docstring that mentions the hidden test labels.\n'
            '    And continues on a second line.\n'
            '    """\n'
            '    return 1\n',
            encoding="utf-8")
        code = "".join(line for _, line in CHECK._code_lines(path))
        assert "hidden test" not in code
        assert "return 1" in code


def test_code_lines_keeps_a_real_identifier():
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "sample.py"
        path.write_text("y_hidden = 1\n", encoding="utf-8")
        code = "".join(line for _, line in CHECK._code_lines(path))
        assert "y_hidden" in code


def test_allowed_data_catches_a_real_hidden_label_read():
    """A genuine read must still be caught - the blanking is not a blanket pass."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        runtime = root / "contest_baselines"
        runtime.mkdir()
        (runtime / "leaky.py").write_text(
            "labels = np.load('hidden_test_labels.npy')\n", encoding="utf-8")
        original = CHECK.ROOT
        try:
            CHECK.ROOT = root
            result = CHECK.check_allowed_data(root / "run")
        finally:
            CHECK.ROOT = original
        assert not result["ok"]
        assert any("hidden label" in problem for problem in result["problems"])


def test_allowed_data_passes_a_clean_runtime():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        runtime = root / "contest_baselines"
        runtime.mkdir()
        (runtime / "clean.py").write_text(
            '"""Nothing here reads a hidden label."""\n'
            "value = 1\n", encoding="utf-8")
        original = CHECK.ROOT
        try:
            CHECK.ROOT = root
            result = CHECK.check_allowed_data(root / "run")
        finally:
            CHECK.ROOT = original
        assert result["ok"], result["problems"]


# ---------------------------------------------------------------- materials
def test_materials_catches_a_raw_jsonl_at_the_top_level():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        package = root / "提交材料_20261125"
        record = package / "03_云端实验记录"
        record.mkdir(parents=True)
        (record / "ledger.jsonl").write_text("{}\n", encoding="utf-8")
        original = CHECK.ROOT
        try:
            CHECK.ROOT = root
            result = CHECK.check_materials(root / "run")
        finally:
            CHECK.ROOT = original
        assert not result["ok"]
        assert any("raw jsonl" in problem for problem in result["problems"])


def test_materials_allows_a_raw_jsonl_inside_the_evidence_folder():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        package = root / "提交材料_20261125"
        record = package / "03_云端实验记录"
        (record / "原始证据").mkdir(parents=True)
        (record / "原始证据" / "ledger.jsonl").write_text("{}\n", encoding="utf-8")
        original = CHECK.ROOT
        try:
            CHECK.ROOT = root
            result = CHECK.check_materials(root / "run")
        finally:
            CHECK.ROOT = original
        # The other folders are missing in this temporary package, so only
        # the raw-file rule is asserted here.
        assert not any("raw jsonl" in problem for problem in result["problems"])
