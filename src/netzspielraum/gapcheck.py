"""Check the band assumption of the bisection on selected cases of a run.

The production search assumes that every power below an admissible one is
admissible, too. This module probes a raster from zero to the search end,
re-solves the stored interval ends and refines every change of status. It only
reads a run and leaves the search unchanged.

A raster is a plausibility check, not a proof: a gap narrower than the raster
step between two probes of equal status stays undetected.
"""

import copy
import json
import math
import secrets
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from netzspielraum.analysis import load_run
from netzspielraum.capacity import (
    DIRECTIONS,
    NUMERICAL_KINDS,
    add_connection,
    classify_baseline,
    set_connection_power,
)
from netzspielraum.grid import apply_time_step
from netzspielraum.manifest import compute_baseline_identity, git_state, hash_sources
from netzspielraum.solver import (
    LimitCheck,
    check_against_baseline,
    describe_scope,
    solve_state,
)

ADMISSIBLE = "admissible"
INADMISSIBLE = "physically_inadmissible"
UNKNOWN = "numerically_unknown"
CATEGORIES = (
    "violated",
    "near_zero",
    "physical_limit",
    "search_limit",
    "numerical",
    "limit_element",
    "unremarkable",
    "high_load",
    "high_generation",
    "unavailable",
)
BANDS = {"clean": "absolute", "violated": "relative_diagnostic", "failed": "none"}
KEYS = ["bus", "step", "direction"]
PROBE_COLUMNS = [
    "p_mw",
    "source",
    "status",
    "kind",
    "element_type",
    "element_index",
    "value",
]
PROBE_TYPES = {"element_type": "string", "element_index": "Int64", "value": "float64"}


def classify_probe(check: LimitCheck) -> str:
    """Map a limit check to one of the three probe states."""
    if check.allowed:
        return ADMISSIBLE
    if check.kind in (*NUMERICAL_KINDS, "no_baseline"):
        return UNKNOWN
    return INADMISSIBLE


def validate_settings(settings: Mapping) -> None:
    """Raise if the raster or sample settings are unusable."""
    step = float(settings["raster_step_p_mw"])
    refine = float(settings["refine_step_p_mw"])
    if not 0.0 < refine < step:
        raise ValueError("Expected: 0 < refine_step_p_mw < raster_step_p_mw")
    if int(settings["n_per_category"]) < 1:
        raise ValueError("n_per_category must be at least 1")


def raster_points(p_end_mw: float, step_p_mw: float) -> list[float]:
    """Powers from zero to p_end_mw, both included."""
    if not step_p_mw > 0 or not p_end_mw > 0:
        raise ValueError("p_end_mw and step_p_mw must be positive")
    n_steps = math.ceil(p_end_mw / step_p_mw - 1e-9)
    inner = [round(i * step_p_mw, 9) for i in range(n_steps)]
    return [*inner, float(p_end_mw)]


def probe_case(
    evaluate: Callable[[float], LimitCheck],
    p_end_mw: float,
    settings: Mapping,
    interval_ends: Sequence[float],
) -> pd.DataFrame:
    """Probe one case and return one row per tested power, sorted by power.

    interval_ends are tested with exactly the given values. Between neighbours
    of different status a finer raster is added once.
    """
    probes: dict[float, dict] = {}

    def probe(p_mw: float, source: str) -> None:
        check = evaluate(p_mw)
        probes[p_mw] = {
            "p_mw": p_mw,
            "source": source,
            "status": classify_probe(check),
            "kind": check.kind,
            "element_type": check.element_type,
            "element_index": check.element_index,
            "value": check.value,
        }

    for p_mw in interval_ends:
        probe(float(p_mw), "interval_end")
    for p_mw in raster_points(p_end_mw, float(settings["raster_step_p_mw"])):
        if p_mw not in probes:
            probe(p_mw, "raster")

    refine_mw = float(settings["refine_step_p_mw"])
    tested = sorted(probes)
    for low, high in zip(tested, tested[1:], strict=False):
        if probes[low]["status"] == probes[high]["status"]:
            continue
        for i in range(1, math.ceil((high - low) / refine_mw)):
            p_mw = low + i * refine_mw
            if p_mw < high - 1e-9:
                probe(p_mw, "refine")

    ordered = [probes[p] for p in sorted(probes)]
    return pd.DataFrame(ordered, columns=PROBE_COLUMNS).astype(PROBE_TYPES)


def assess_probes(
    probes: pd.DataFrame,
    search_status: str,
    p_last_allowed_mw: float | None,
    p_first_rejected_mw: float | None,
) -> dict:
    """Judge one case.

    A gap is an admissible power above a non-admissible one. Physical and
    numerical gaps are reported separately. contradicts_capacity is True if a
    tested power up to the stored capacity is not admissible.
    """
    ordered = probes.sort_values("p_mw")
    p_mw, status = ordered.p_mw.to_numpy(), ordered.status.to_numpy()
    status_at = dict(zip(p_mw, status, strict=True))

    def first(state):
        found = p_mw[status == state]
        return found.min() if len(found) else math.inf

    def has_admissible_above(limit_mw):
        return bool(((status == ADMISSIBLE) & (p_mw > limit_mw)).any())

    first_bad = min(first(INADMISSIBLE), first(UNKNOWN))
    reentry = p_mw[(status == ADMISSIBLE) & (p_mw > first_bad)]

    expected = {p_last_allowed_mw: ADMISSIBLE}
    if search_status == "physical_limit":
        expected[p_first_rejected_mw] = INADMISSIBLE
    elif search_status == "numerical_limit":
        expected[p_first_rejected_mw] = UNKNOWN

    return {
        "physical_gap": has_admissible_above(first(INADMISSIBLE)),
        "numerical_gap": has_admissible_above(first(UNKNOWN)),
        "ends_reproduced": all(status_at.get(p) == s for p, s in expected.items()),
        "contradicts_capacity": bool(first_bad <= p_last_allowed_mw),
        "first_non_admissible_p_mw": None if math.isinf(first_bad) else first_bad,
        "reentry_p_mw": reentry.min() if len(reentry) else None,
    }


def system_totals(profiles: Mapping) -> pd.DataFrame:
    """Total load and sgen active power per time step."""
    return pd.DataFrame(
        {
            "load_p_mw": profiles[("load", "p_mw")].sum(axis=1),
            "sgen_p_mw": profiles[("sgen", "p_mw")].sum(axis=1),
        }
    )


def _spread(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    """n rows spread evenly from the first to the last row."""
    if len(frame) <= n:
        return frame
    return frame.iloc[np.unique(np.linspace(0, len(frame) - 1, n).round().astype(int))]


def select_cases(
    table: pd.DataFrame,
    system: pd.DataFrame,
    settings: Mapping,
    near_zero_mw: float,
) -> pd.DataFrame:
    """Choose the cases of a run deterministically, with the reasons.

    Each category is sampled per bus and direction. full_coverage lists bus and
    direction for which every step without usable absolute capacity is taken.
    """
    validate_settings(settings)
    n = int(settings["n_per_category"])
    full = {(e["bus"], e["direction"]) for e in settings["full_coverage"]}
    present = set(zip(table.bus, table.direction, strict=True))
    if not full <= present:
        raise ValueError(f"full_coverage not in the run: {sorted(full - present)}")

    reasons: dict[tuple, list[str]] = {}
    for key, group in table.sort_values(KEYS).groupby(["bus", "direction"]):
        group = group.reset_index(drop=True)
        clean = group.baseline_status == "clean"
        near_zero = clean & (group.absolute_capacity_mw <= near_zero_mw)
        limited = (
            clean
            & (group.search_status == "physical_limit")
            & (group.absolute_capacity_mw > near_zero_mw)
        )
        median = group.absolute_capacity_mw[limited].median()
        usual = group[limited & (group.n_failed_probes == 0)]
        distance = (usual.absolute_capacity_mw - median).abs()
        totals = system.loc[group.step]
        chosen = {
            "violated": _spread(group[group.baseline_status == "violated"], n),
            "near_zero": _spread(group[near_zero], n),
            "physical_limit": _spread(
                group[limited].sort_values(["absolute_capacity_mw", "step"]), n
            ),
            "search_limit": _spread(group[group.search_status == "search_limit"], n),
            "numerical": _spread(
                group[
                    group.search_status.isin(["numerical_limit", "no_baseline"])
                    | (group.n_failed_probes > 0)
                ],
                n,
            ),
            # first step of every distinct limiting element
            "limit_element": group[group.limit_element_type.notna()].drop_duplicates(
                ["rejection_kind", "limit_element_type", "limit_element_index"]
            ),
            "unremarkable": usual.loc[distance.sort_values(kind="stable").index[:n]],
        }
        for category, column in [
            ("high_load", "load_p_mw"),
            ("high_generation", "sgen_p_mw"),
        ]:
            top = totals[column].sort_values(ascending=False, kind="stable").index[:n]
            chosen[category] = group[group.step.isin(top)]
        if key in full:
            violated = group.baseline_status == "violated"
            chosen["unavailable"] = group[violated | near_zero]

        for category in CATEGORIES:
            for step in chosen.get(category, group.iloc[:0]).step:
                case = (int(key[0]), int(step), key[1])
                reasons.setdefault(case, []).append(category)

    rows = [(*case, ";".join(found)) for case, found in sorted(reasons.items())]
    return pd.DataFrame(rows, columns=[*KEYS, "reasons"])


def summarize_selection(cases: pd.DataFrame) -> pd.DataFrame:
    """Cases per bus, direction and category, including empty categories."""
    rows = []
    for (bus, direction), group in cases.groupby(["bus", "direction"]):
        found = group.reasons.str.split(";").explode().value_counts()
        rows += [
            {
                "bus": bus,
                "direction": direction,
                "category": category,
                "n_cases": int(found.get(category, 0)),
            }
            for category in CATEGORIES
        ]
    return pd.DataFrame(rows)


def summarize_findings(cases: pd.DataFrame) -> pd.DataFrame:
    """Count findings per bus, direction and kind of band."""
    flags = cases.assign(
        physical_gap=cases.physical_gap.eq(True),
        numerical_gap=cases.numerical_gap.eq(True),
        not_reproduced=cases.ends_reproduced.eq(False),
        contradicts_capacity=cases.contradicts_capacity.eq(True),
    )
    return (
        flags.groupby(["bus", "direction", "band"])
        .agg(
            n_cases=("n_probes", "size"),
            n_probes=("n_probes", "sum"),
            physical_gap=("physical_gap", "sum"),
            numerical_gap=("numerical_gap", "sum"),
            not_reproduced=("not_reproduced", "sum"),
            contradicts_capacity=("contradicts_capacity", "sum"),
        )
        .reset_index()
    )


def check_cases(
    net,
    profiles: Mapping,
    bus: int,
    rows: pd.DataFrame,
    config: Mapping,
    settings: Mapping,
) -> tuple[list[dict], list[pd.DataFrame]]:
    """Probe the selected rows of one connection bus. The net is modified.

    Returns one summary per case and the probes of each solved case.
    """
    connection = add_connection(net, bus)
    cos_phi = float(config["capacity"]["cos_phi"])
    p_end_mw = float(config["capacity"]["p_max_mw"])

    summaries, all_probes = [], []
    for row in rows.itertuples(index=False):
        apply_time_step(net, profiles, row.step)
        set_connection_power(net, connection, "import", 0.0, cos_phi)
        baseline = solve_state(net)
        status = classify_baseline(baseline, config["limits"]).status
        if status != row.baseline_status:
            raise ValueError(
                f"Base case of bus {bus}, step {row.step} is {status}, "
                f"the run says {row.baseline_status}"
            )
        summary = {
            "bus": bus,
            "step": row.step,
            "timestamp": row.timestamp,
            "direction": row.direction,
            "reasons": row.reasons,
            "baseline_status": status,
            "band": BANDS[status],
            "search_status": row.search_status,
            "p_last_allowed_mw": row.p_last_allowed_mw,
            "p_first_rejected_mw": row.p_first_rejected_mw,
            "n_probes": 0,
        }
        if status != "failed":

            def evaluate(p_mw, direction=row.direction, state=baseline):
                set_connection_power(net, connection, direction, p_mw, cos_phi)
                return check_against_baseline(net, state, config["limits"])

            ends = [
                p
                for p in (row.p_last_allowed_mw, row.p_first_rejected_mw)
                if pd.notna(p)
            ]
            probes = probe_case(evaluate, p_end_mw, settings, ends)
            summary["n_probes"] = len(probes)
            summary |= assess_probes(
                probes,
                row.search_status,
                row.p_last_allowed_mw,
                row.p_first_rejected_mw,
            )
            for position, value in enumerate((bus, row.step, row.direction)):
                probes.insert(position, KEYS[position], value)
            all_probes.append(probes)
        summaries.append(summary)
    return summaries, all_probes


def run_gapcheck(
    run_dir: Path,
    load_inputs: Callable,
    settings: Mapping,
    repo_dir: Path,
) -> Path:
    """Check a stored run and write the result below its directory.

    load_inputs returns (net, profiles, time_axis) like for the run. The inputs
    must yield the baseline_id of the run. Limits and search settings are taken
    from the manifest, not from the current config file.
    """
    run_dir = Path(run_dir)
    validate_settings(settings)
    run = load_run(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    net, profiles, time_axis = load_inputs()
    identity = compute_baseline_identity(net, profiles, time_axis)
    if identity.baseline_id != manifest["baseline_id"]:
        raise ValueError(
            "Inputs, code or packages differ from the run: baseline_id "
            f"{identity.baseline_id[:12]} != {manifest['baseline_id'][:12]}"
        )

    cases = select_cases(
        run.table,
        system_totals(profiles),
        settings,
        float(run.config["capacity"]["tolerance_p_mw"]),
    )
    selected = cases.merge(run.table, on=KEYS, validate="one_to_one")

    summaries, probes = [], []
    for bus, rows in selected.groupby("bus"):
        found, tested = check_cases(
            copy.deepcopy(net), profiles, int(bus), rows, run.config, settings
        )
        summaries += found
        probes += tested
    empty = pd.DataFrame(columns=[*KEYS, *PROBE_COLUMNS])  # only failed base cases
    probe_table = pd.concat(probes or [empty], ignore_index=True)

    now = datetime.now(UTC)
    out_dir = run_dir / "gapcheck" / f"{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    out_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(summaries).to_csv(out_dir / "cases.csv", index=False)
    probe_table.to_csv(out_dir / "probes.csv", index=False)
    summarize_selection(cases).to_csv(out_dir / "selection.csv", index=False)
    info = {
        "run_id": run.run_id,
        "baseline_id": identity.baseline_id,
        "created_utc": now.isoformat(),
        "git": git_state(repo_dir),
        "source_hash": hash_sources(Path(__file__).parent.glob("*.py")),
        "settings": dict(settings),
        "limits": run.config["limits"],
        "capacity": run.config["capacity"],
        "scope": describe_scope(net, run.config["limits"]),
        "n_cases": len(summaries),
        "n_probes": len(probe_table),
    }
    text = json.dumps(info, indent=2)
    (out_dir / "gapcheck.json").write_text(text + "\n", encoding="utf-8")
    return out_dir
