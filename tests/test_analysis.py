"""Tests for the evaluation of a stored capacity run."""

import json

import pandas as pd
import pytest
from test_runner import CONFIG as RUN_CONFIG
from test_runner import load_inputs

from netzspielraum.analysis import (
    build_report,
    check_consistency,
    load_run,
    summarize_baseline,
    summarize_capacity,
    summarize_limits,
    summarize_status,
    write_report,
)
from netzspielraum.runner import RESULT_FORMAT_VERSION, SUMMARY_FILE, execute_run

NAN = float("nan")
CONFIG = {
    "window": {"start_step": 10, "n_steps": 3},
    "capacity": {"connection_buses": [15, 69], "tolerance_p_mw": 0.05},
}
# step: (baseline_status, search_status, capacity_mw)
CASES = {
    10: ("clean", "physical_limit", 0.02),
    11: ("violated", "physical_limit", 2.0),
    12: ("failed", "no_baseline", NAN),
}


def build_table():
    rows = []
    for bus in (15, 69):
        for step, (status, search, capacity) in CASES.items():
            for direction in ("import", "export"):
                violated = status == "violated"
                limited = search == "physical_limit"
                rows.append(
                    {
                        "run_id": "run-1",
                        "bus": bus,
                        "step": step,
                        "timestamp": f"t{step}",
                        "direction": direction,
                        "baseline_status": status,
                        "baseline_kind": "overvoltage" if violated else None,
                        "baseline_element_type": "bus" if violated else None,
                        "baseline_element_index": 14 if violated else None,
                        "baseline_value": 1.06 if violated else NAN,
                        "search_status": search,
                        "absolute_capacity_mw": (
                            capacity if status == "clean" else NAN
                        ),
                        "relative_capacity_mw": capacity,
                        "rejection_kind": "overload" if limited else None,
                        "limit_element_type": "line" if limited else None,
                        "limit_element_index": 3 if limited else None,
                    }
                )
    table = pd.DataFrame(rows)
    for column in ("baseline_element_index", "limit_element_index"):
        table[column] = table[column].astype("Int64")
    return table


def write_run(run_dir, table, version=RESULT_FORMAT_VERSION):
    run_dir.mkdir()
    manifest = {"run_id": "run-1", "inputs": {"config": CONFIG}}
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    entries = []
    for bus, part in table.groupby("bus"):
        part.to_parquet(run_dir / f"capacity_bus_{bus}.parquet", index=False)
        entries.append({"bus": int(bus), "rows": len(part)})
    summary = {"result_format_version": version, "buses": entries}
    (run_dir / SUMMARY_FILE).write_text(json.dumps(summary), encoding="utf-8")
    return run_dir


def test_load_run_reads_all_buses(tmp_path):
    run = load_run(write_run(tmp_path / "run-1", build_table()))
    assert run.run_id == "run-1"
    assert run.config == CONFIG
    assert len(run.table) == 12


def test_load_run_rejects_another_format(tmp_path):
    run_dir = write_run(tmp_path / "run-1", build_table(), version=1)
    with pytest.raises(ValueError):
        load_run(run_dir)


def test_load_run_rejects_a_wrong_row_count(tmp_path):
    run_dir = write_run(tmp_path / "run-1", build_table())
    part = pd.read_parquet(run_dir / "capacity_bus_15.parquet")
    part.iloc[:-1].to_parquet(run_dir / "capacity_bus_15.parquet", index=False)
    with pytest.raises(ValueError):
        load_run(run_dir)


def test_check_consistency_accepts_a_complete_table():
    check_consistency(build_table(), "run-1", CONFIG)


@pytest.mark.parametrize(
    "column,value",
    [
        ("run_id", "other"),
        ("step", 99),
        ("direction", "import"),
        ("bus", 16),
        ("baseline_status", "unknown"),
        ("baseline_status", "violated"),  # differs from the other rows of the step
        ("search_status", None),
    ],
)
def test_check_consistency_rejects_broken_tables(column, value):
    table = build_table()
    table.loc[1, column] = value  # bus 15, step 10, export
    with pytest.raises(ValueError):
        check_consistency(table, "run-1", CONFIG)


def test_check_consistency_rejects_a_lost_time_step():
    table = build_table()
    with pytest.raises(ValueError):
        check_consistency(table[table.step != 12], "run-1", CONFIG)


def test_summarize_status_keeps_every_row():
    summary = summarize_status(build_table())
    assert summary.n_steps.sum() == 12
    assert len(summary) == 12
    assert set(summary.hours) == {0.25}


def test_summarize_capacity_uses_one_baseline_status():
    table = build_table()
    absolute = summarize_capacity(table, "absolute_capacity_mw", "clean", 0.05)
    relative = summarize_capacity(table, "relative_capacity_mw", "violated", 0.05)
    assert len(absolute) == len(relative) == 4
    assert list(absolute.n_steps) == [1] * 4
    assert list(absolute.min_mw) == [0.02] * 4
    assert list(absolute.n_near_zero) == [1] * 4
    assert list(absolute.min_step) == [10] * 4
    assert list(absolute.min_timestamp) == ["t10"] * 4
    assert list(relative.min_mw) == [2.0] * 4
    assert list(relative.n_near_zero) == [0] * 4


def test_summarize_capacity_keeps_groups_without_values():
    table = build_table()
    empty = summarize_capacity(table, "absolute_capacity_mw", "failed", 0.05)
    assert len(empty) == 4
    assert list(empty.n_steps) == [1] * 4
    assert list(empty.n_missing) == [1] * 4
    assert empty.min_mw.isna().all()
    assert empty.share_near_zero.isna().all()


def test_summarize_limits_keeps_rows_without_an_element():
    summary = summarize_limits(build_table())
    assert summary.n_steps.sum() == 12
    assert summary.limit_element_type.isna().sum() == 4


def test_summarize_baseline_counts_each_step_once():
    summary = summarize_baseline(build_table())
    assert summary.n_steps.sum() == 2  # one violated and one failed step
    violated = summary[summary.baseline_status == "violated"].iloc[0]
    assert (violated.min_value, violated.max_value) == (1.06, 1.06)


def test_build_and_write_report(tmp_path):
    run = load_run(write_run(tmp_path / "run-1", build_table()))
    report = build_report(run)
    assert set(report) == {
        "status",
        "absolute_clean",
        "relative_violated",
        "limits",
        "baseline",
    }
    paths = write_report(report, tmp_path / "analysis")
    assert sorted(path.stem for path in paths) == sorted(report)
    assert all(path.exists() for path in paths)


def test_report_of_a_real_run(tmp_path):
    run = load_run(execute_run(RUN_CONFIG, load_inputs, tmp_path, tmp_path))
    report = build_report(run)
    for name in ("status", "limits"):
        assert report[name].n_steps.sum() == len(run.table)
