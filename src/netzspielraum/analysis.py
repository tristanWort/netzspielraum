"""Evaluate one stored capacity run without losing cases.

Absolute capacity is evaluated for clean base cases only, relative capacity for
violated ones only. The two are never mixed in one figure.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from netzspielraum.capacity import BASELINE_STATUSES, DIRECTIONS, SEARCH_STATUSES
from netzspielraum.runner import RESULT_FORMAT_VERSION, SUMMARY_FILE

STEP_HOURS = 0.25
GROUP = ["bus", "direction"]
BASELINE_COLUMNS = [
    "baseline_status",
    "baseline_kind",
    "baseline_element_type",
    "baseline_element_index",
]
LIMIT_COLUMNS = ["rejection_kind", "limit_element_type", "limit_element_index"]


@dataclass(frozen=True)
class Run:
    """All rows of one run with the configuration it was computed with."""

    run_id: str
    config: dict
    table: pd.DataFrame


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_consistency(table: pd.DataFrame, run_id: str, config: Mapping) -> None:
    """Raise if rows are missing, duplicated or contradict each other."""
    window = config["window"]
    start = window["start_step"]
    steps = set(range(start, start + window["n_steps"]))
    buses = set(config["capacity"]["connection_buses"])

    if set(table.run_id) != {run_id}:
        raise ValueError("Rows belong to another run")
    if not table.baseline_status.isin(BASELINE_STATUSES).all():
        raise ValueError("Unknown baseline_status")
    if not table.search_status.isin(SEARCH_STATUSES).all():
        raise ValueError("Unknown search_status")
    keys = set(zip(table.bus, table.step, table.direction, strict=True))
    expected = {(b, s, d) for b in buses for s in steps for d in DIRECTIONS}
    if keys != expected or len(table) != len(expected):
        raise ValueError("Missing, unexpected or duplicated rows")
    variants = table.groupby("step")[BASELINE_COLUMNS].nunique(dropna=False)
    if (variants > 1).any().any():
        raise ValueError("Base case differs between buses or directions")


def load_run(run_dir: Path) -> Run:
    """Read a complete run and verify it."""
    run_dir = Path(run_dir)
    summary = _read_json(run_dir / SUMMARY_FILE)
    if summary["result_format_version"] != RESULT_FORMAT_VERSION:
        raise ValueError("Unsupported result format")
    manifest = _read_json(run_dir / "manifest.json")
    config = manifest["inputs"]["config"]

    parts = []
    for entry in summary["buses"]:
        part = pd.read_parquet(run_dir / f"capacity_bus_{entry['bus']}.parquet")
        if len(part) != entry["rows"]:
            raise ValueError(f"Row count of bus {entry['bus']} differs from summary")
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    check_consistency(table, manifest["run_id"], config)
    return Run(manifest["run_id"], config, table)


def _count(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Count rows per combination, missing values form their own group."""
    return table.groupby(columns, dropna=False).size().reset_index(name="n_steps")


def summarize_status(table: pd.DataFrame) -> pd.DataFrame:
    """Steps and hours per bus, direction, base case and search status."""
    summary = _count(table, [*GROUP, "baseline_status", "search_status"])
    summary["hours"] = summary.n_steps * STEP_HOURS
    return summary


def summarize_capacity(
    table: pd.DataFrame, column: str, baseline_status: str, near_zero_mw: float
) -> pd.DataFrame:
    """Statistics of one capacity column for one kind of base case.

    Every bus and direction gets a row, also without any value. Missing values
    are counted and never treated as 0 MW. min_step is the first step with the
    smallest value.
    """
    rows = []
    for (bus, direction), group in table.groupby(GROUP):
        selected = group[group.baseline_status == baseline_status]
        values = selected[column].dropna()
        near_zero = int((values <= near_zero_mw).sum())
        lowest = selected.loc[values.idxmin()] if len(values) else None
        rows.append(
            {
                "bus": bus,
                "direction": direction,
                "n_steps": len(selected),
                "n_missing": len(selected) - len(values),
                "min_mw": values.min(),
                "median_mw": values.median(),
                "max_mw": values.max(),
                "n_near_zero": near_zero,
                "share_near_zero": near_zero / len(values) if len(values) else None,
                "min_step": None if lowest is None else lowest["step"],
                "min_timestamp": None if lowest is None else lowest["timestamp"],
            }
        )
    return pd.DataFrame(rows)


def summarize_limits(table: pd.DataFrame) -> pd.DataFrame:
    """Count the limiting elements, most frequent first per bus and direction."""
    columns = [*GROUP, "baseline_status", "search_status", *LIMIT_COLUMNS]
    return _count(table, columns).sort_values(
        [*GROUP, "n_steps"], ascending=[True, True, False], ignore_index=True
    )


def summarize_baseline(table: pd.DataFrame) -> pd.DataFrame:
    """Worst element of the base cases that are not clean, per time step."""
    unclean = table[table.baseline_status != "clean"].drop_duplicates("step")
    grouped = unclean.groupby(BASELINE_COLUMNS, dropna=False)
    return grouped.agg(
        n_steps=("step", "size"),
        min_value=("baseline_value", "min"),
        max_value=("baseline_value", "max"),
    ).reset_index()


def build_report(run: Run) -> dict[str, pd.DataFrame]:
    """All summaries of a run, using the tolerances it was computed with."""
    near_zero_mw = float(run.config["capacity"]["tolerance_p_mw"])
    return {
        "status": summarize_status(run.table),
        "absolute_clean": summarize_capacity(
            run.table, "absolute_capacity_mw", "clean", near_zero_mw
        ),
        "relative_violated": summarize_capacity(
            run.table, "relative_capacity_mw", "violated", near_zero_mw
        ),
        "limits": summarize_limits(run.table),
        "baseline": summarize_baseline(run.table),
    }


def write_report(report: Mapping, output_dir: Path) -> list[Path]:
    """Write one CSV file per summary. Derived files may be overwritten."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in report.items():
        path = output_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths
