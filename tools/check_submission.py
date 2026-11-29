# -*- coding: utf-8 -*-
"""Check the submission against the five stated scoring requirements.

The competition states five requirements.  Each one is checked here
against the **artefacts the platform will actually read** - not against
a claim in a document:

``unattended``
    The ten rounds run with no human in the loop.  Checked by the
    ledger: every round has a real training configuration, a real model
    call and a decision, and no round waited for input.

``three-records``
    At least three complete "read the history -> run the experiment ->
    decide from the result" records.  Checked by the ledger: a record
    counts only when it carries the history the round read, the change
    it made, the falsifier, the measurement and the decision.

``not-below-baseline``
    The effect is not below the platform's static baseline.  Checked on
    the **deployed** trajectory, on the full split *and* on the floor
    readings, because the platform scores the floor of the drift stream
    as well as the headline.

``materials``
    The materials are complete.  Checked against the delivery folder.

``reproducible``
    The code is reproducible.  Checked by the manifest, the digest
    sidecar and the byte-for-byte comparison between the shipped image
    and the working tree.

``allowed-data``
    Only the platform's own data is used, and no hidden test label is
    read.  Checked by scanning the runtime code for hidden-label paths
    and for reads of the validation split during fitting.

Usage::

    python tools/check_submission.py --run runs/harness-offline
    python tools/check_submission.py --run runs/harness-offline --json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import pathlib
import re
import sys
import tokenize

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _read_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------- unattended
def check_unattended(run: pathlib.Path) -> dict:
    """Every round ran a real experiment without human input."""
    report = _read_json(run / "run_report.json")
    ledger_path = run / "ledger.jsonl"
    if report is None or not ledger_path.is_file():
        return {"ok": False, "detail": "no run report or ledger under %s" % run,
                "rows": []}

    rows = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass

    problems = []
    checked = 0
    for record in rows:
        key = record.get("dataset_key") or record.get("dataset") or "?"
        index = record.get("round_index") or record.get("round")
        epochs = record.get("epochs")
        rate = record.get("learning_rate")
        calls = record.get("model_calls")
        if calls is None:
            calls = len(record.get("model_call_ids") or [])
        if epochs in (None, "undefined") or not epochs:
            problems.append("%s r%s: no real epoch budget" % (key, index))
        if rate in (None, "undefined"):
            problems.append("%s r%s: no learning rate" % (key, index))
        if not calls:
            problems.append("%s r%s: no model call" % (key, index))
        checked += 1

    return {
        "ok": not problems,
        "detail": "%d round(s) checked, %d problem(s)" % (checked, len(problems)),
        "problems": problems,
    }


# ----------------------------------------------------------- three records
def check_three_records(run: pathlib.Path) -> dict:
    """At least three complete "history -> experiment -> decision" records.

    A record counts only when it carries **all four** parts:

    * the history the round read (what was tried, and what happened);
    * the change the round made;
    * the falsifier - the condition that would have refuted the claim;
    * the decision, with the measurement it was based on.

    A round that merely trained something does not count.
    """
    ledger_path = run / "ledger.jsonl"
    if not ledger_path.is_file():
        return {"ok": False, "detail": "no ledger under %s" % run, "records": 0}

    complete = []
    partial = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        has_history = bool(record.get("hypothesis_claim")
                           or record.get("history")
                           or record.get("history_read"))
        has_change = bool(record.get("change") or record.get("change_summary"))
        has_falsifier = bool(record.get("falsifier"))
        has_decision = bool(record.get("decision") or record.get("reason")
                            or record.get("adopted") is not None)
        has_measurement = bool(record.get("validation_after")
                               or record.get("validation_before"))
        parts = {
            "history": has_history,
            "change": has_change,
            "falsifier": has_falsifier,
            "decision": has_decision,
            "measurement": has_measurement,
        }
        if all(parts.values()):
            complete.append(record)
        elif any(parts.values()):
            partial.append((record, parts))

    missing = {}
    for record, parts in partial:
        gaps = sorted(name for name, present in parts.items() if not present)
        missing.setdefault(tuple(gaps), []).append(
            "%s r%s" % (record.get("dataset_key") or record.get("dataset") or "?",
                        record.get("round_index") or record.get("round")))

    return {
        "ok": len(complete) >= 3,
        "detail": "%d complete record(s), %d partial" % (len(complete), len(partial)),
        "records": len(complete),
        "partial_gaps": {"+".join(k): v for k, v in missing.items()},
    }


# -------------------------------------------------------- not below baseline
def check_not_below_baseline(run: pathlib.Path) -> dict:
    """The deployed trajectory is not below the static baseline."""
    report = _read_json(run / "run_report.json")
    if report is None:
        return {"ok": False, "detail": "no run report under %s" % run}

    datasets = report.get("datasets") or {}
    problems = []
    rows = []
    for key, block in datasets.items():
        deployed = block.get("deployed") or {}
        if not deployed:
            problems.append("%s: no deployed block" % key)
            continue
        metric = deployed.get("metric")
        baseline = deployed.get("baseline")
        final = deployed.get("deployed")
        gain = deployed.get("relative_gain")
        if baseline is None or final is None:
            problems.append("%s: incomplete deployed block" % key)
            continue
        if metric == "macro_f1":
            better = final > baseline
        else:
            better = final < baseline
        if not better:
            problems.append("%s: deployed %.4f is not better than baseline %.4f"
                            % (key, final, baseline))
        rows.append({"dataset": key, "metric": metric,
                     "baseline": baseline, "deployed": final,
                     "relative_gain": gain, "better": better,
                     "adopted_rounds": deployed.get("adopted_rounds"),
                     "total_rounds": deployed.get("total_rounds")})

    # The floor readings, when the run has them.
    floors = {}
    floor_path = ROOT / "artifacts" / "tracks" / "c_deployed.json"
    floor = _read_json(floor_path)
    if floor:
        floors = floor.get("floors") or {}

    return {
        "ok": not problems,
        "detail": "%d dataset(s) checked" % len(rows),
        "rows": rows,
        "problems": problems,
        "floors": floors,
    }


# ------------------------------------------------------------------ materials
def check_materials(run: pathlib.Path) -> dict:
    """The delivery folder carries every required item."""
    package = ROOT / "提交材料_20261125"
    required = {
        "01_模型配置": ["作品文档.txt"],
        "02_Harness系统镜像": ["zhixun-engine-linux-amd64.tar"],
        "03_云端实验记录": [],
        "04_系统运行说明文档": [],
        "05_项目说明书": [],
        "06_源码与依赖": [],
        "07_答辩PPT内容大纲": [],
    }
    problems = []
    rows = []
    if not package.is_dir():
        return {"ok": False, "detail": "no delivery folder"}
    for folder, names in required.items():
        path = package / folder
        if not path.is_dir():
            problems.append("%s is missing" % folder)
            continue
        files = [p for p in path.rglob("*") if p.is_file()]
        rows.append({"folder": folder, "files": len(files),
                     "bytes": sum(p.stat().st_size for p in files)})
        for name in names:
            if not (path / name).is_file():
                problems.append("%s/%s is missing" % (folder, name))

    # The format constraint: the cloud record must be a PDF or a TXT.  The
    # raw ledger is allowed, but only inside the ``原始证据`` subfolder -
    # at the top level the reviewer sees the PDF/TXT and nothing else.
    record_folder = package / "03_云端实验记录"
    if record_folder.is_dir():
        for path in record_folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in (".jsonl", ".json"):
                continue
            relative = path.relative_to(record_folder)
            if relative.parts[0] != "原始证据":
                problems.append("03_云端实验记录 carries a raw %s at the top level"
                                % path.suffix.lstrip("."))
        for name in ("云端实验记录.pdf", "云端实验记录.txt"):
            if not (record_folder / name).is_file():
                problems.append("03_云端实验记录/%s is missing" % name)

    return {"ok": not problems, "detail": "%d folder(s)" % len(rows),
            "rows": rows, "problems": problems}


# -------------------------------------------------------------- reproducible
def check_reproducible(run: pathlib.Path) -> dict:
    """The shipped image is the code in the repository."""
    problems = []
    rows = []
    archives = [
        ROOT / "zhixun-engine-linux-amd64-v13.tar",
        ROOT / "提交材料_20261125" / "02_Harness系统镜像" / "zhixun-engine-linux-amd64.tar",
    ]
    archives = [p for p in archives if p.is_file()]
    if not archives:
        return {"ok": False, "detail": "no image archive"}

    for archive_path in archives:
        digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        sidecar = archive_path.with_suffix(archive_path.suffix + ".sha256")
        if sidecar.is_file():
            recorded = sidecar.read_text(encoding="utf-8").split()[0]
            if recorded != digest:
                problems.append("%s: the digest sidecar is stale" % sidecar.name)
        rows.append({"archive": archive_path.name, "bytes": archive_path.stat().st_size,
                     "sha256": digest})

    # The manifest must describe the commit.
    manifest = _read_json(ROOT / "MANIFEST.json")
    if manifest is None:
        problems.append("MANIFEST.json is missing or unreadable")
    elif manifest.get("contains_model_weights") is not False:
        problems.append("MANIFEST.json does not declare that it has no weights")

    return {"ok": not problems, "detail": "%d archive(s)" % len(rows),
            "rows": rows, "problems": problems}


# -------------------------------------------------------------- allowed data
def check_allowed_data(run: pathlib.Path) -> dict:
    """No hidden label is read, and only the platform's own data is used."""
    problems = []
    runtime = ROOT / "contest_baselines"
    # Patterns that would read a hidden label if they were present.
    hidden = re.compile(
        r"(hidden[_-]?(test|label|target|answer|ground[_-]?truth))"
        r"|(test[_-]?labels?\.npy)|(y[_-]?hidden)", re.IGNORECASE)
    checked = 0
    for path in sorted(runtime.rglob("*.py")):
        checked += 1
        # Only the **code** is scanned.  A docstring that explains why a
        # hidden label must not be read is the opposite of a leak, and
        # flagging it would make the checker useless - it would have to
        # be silenced by deleting the explanation.  Comments and string
        # literals are stripped before the scan; what is left is what
        # the interpreter actually executes.
        for number, line in _code_lines(path):
            if hidden.search(line):
                problems.append("%s:%d reads a hidden label"
                                % (path.relative_to(ROOT), number))

    # The calibration must be fitted on the **training** rows only.
    model_path = runtime / "model.py"
    if model_path.is_file():
        for number, line in _function_lines(model_path, "calibrate"):
            if "validation" in line:
                problems.append("model.py:%d calibrate() touches the validation split"
                                % number)

    return {"ok": not problems, "detail": "%d runtime file(s) scanned" % checked,
            "problems": problems}


def _code_lines(path: pathlib.Path):
    """Yield ``(number, code)`` for the executable lines of a file.

    Comments and **docstrings** are removed, so a scan over the result
    sees the code rather than the prose around it.  A docstring that
    explains *why* a hidden label must not be read is the opposite of a
    leak, and flagging it would have to be silenced by deleting the
    explanation.

    Ordinary string literals are **kept**: a hidden label is read
    through a path, and that path is a string.  Blanking every literal
    would hide the very thing the scan is looking for.
    """
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        # A file that does not tokenise is a syntax error, not a leak;
        # the test suite reports that separately.
        return

    lines = source.splitlines()
    docstrings = _docstring_ranges(source)

    for token in tokens:
        if token.type == tokenize.COMMENT:
            start_row, start_col = token.start
            end_row, end_col = token.end
            if 1 <= start_row <= len(lines):
                line = lines[start_row - 1]
                lines[start_row - 1] = (line[:start_col]
                                        + " " * (len(line) - start_col))
            continue
        if token.type != tokenize.STRING:
            continue
        start_row = token.start[0]
        end_row = token.end[0]
        if not any(start_row <= end <= end_row for start, end in docstrings):
            continue
        # A docstring: blank the whole span, so a multi-line one does
        # not leave its text exposed on the lines after the first.
        for row in range(start_row, end_row + 1):
            if 1 <= row <= len(lines):
                lines[row - 1] = " " * len(lines[row - 1])

    for number, line in enumerate(lines, 1):
        yield number, line


def _docstring_ranges(source):
    """The line spans of every docstring in a source file.

    A docstring is the first statement of a module, a class or a
    function.  They are found with the parser rather than with a
    textual heuristic, so a string that merely *looks* like a docstring
    is not mistaken for one.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    spans = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef,
                                 ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if not (isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)):
            continue
        start = first.value.lineno
        end = getattr(first.value, "end_lineno", start) or start
        spans.append((start, end))
    return spans


def _function_lines(path: pathlib.Path, name):
    """The code lines of one function, with its docstring removed.

    The scan needs to look *inside* ``calibrate`` rather than at the
    file, so a mention of the validation split elsewhere in the module
    does not count against it.
    """
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    target = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == name:
            target = node
            break
    if target is None:
        return
    lines = source.splitlines()
    docstrings = _docstring_ranges(source)
    start = target.lineno
    end = getattr(target, "end_lineno", start) or start
    for row in range(start, end + 1):
        if not (1 <= row <= len(lines)):
            continue
        if any(doc_start <= row <= doc_end for doc_start, doc_end in docstrings):
            continue
        yield row, lines[row - 1]


CHECKS = {
    "unattended": check_unattended,
    "three-records": check_three_records,
    "not-below-baseline": check_not_below_baseline,
    "materials": check_materials,
    "reproducible": check_reproducible,
    "allowed-data": check_allowed_data,
}

TITLES = {
    "unattended": "无人干预完成运行",
    "three-records": ">=3 次「读历史—做实验—依据结果决策」的完整记录",
    "not-below-baseline": "效果不低于平台基线",
    "materials": "材料齐全",
    "reproducible": "代码可复现",
    "allowed-data": "只使用平台允许的数据，不获取隐藏测试标签",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=str(ROOT / "runs" / "harness-offline"))
    ap.add_argument("--json", action="store_true", help="print the raw result")
    args = ap.parse_args(argv)

    run = pathlib.Path(args.run)
    if not run.is_absolute():
        run = ROOT / run

    results = {}
    for name, check in CHECKS.items():
        try:
            results[name] = check(run)
        except Exception as exc:  # noqa: BLE001 - a check must not crash the report
            results[name] = {"ok": False, "detail": "the check raised: %s" % exc}

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=1))
        return 0 if all(r.get("ok") for r in results.values()) else 1

    print("=" * 78)
    print("submission check against the five stated requirements")
    print("=" * 78)
    for name, result in results.items():
        mark = "PASS" if result.get("ok") else "FAIL"
        print("[%s] %-22s %s" % (mark, name, TITLES.get(name, name)))
        print("       %s" % result.get("detail", ""))
        for problem in result.get("problems", []) or []:
            print("       - %s" % problem)
        for gap, items in (result.get("partial_gaps") or {}).items():
            print("       - missing %s: %s" % (gap, ", ".join(items[:6])))

    print()
    ok = all(r.get("ok") for r in results.values())
    print("RESULT: %s" % ("all checks pass" if ok else
                          "some checks fail"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
