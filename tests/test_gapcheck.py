"""Tests for the check of the band assumption behind the bisection."""

import json

import pandapower as pp
import pandas as pd
import pytest

from netzspielraum.gapcheck import (
    ADMISSIBLE,
    INADMISSIBLE,
    UNKNOWN,
    assess_probes,
    classify_probe,
    probe_case,
    raster_points,
    run_gapcheck,
    select_cases,
    summarize_findings,
    summarize_selection,
    system_totals,
    validate_settings,
)
from netzspielraum.runner import execute_run
from netzspielraum.solver import LimitCheck

SETTINGS = {
    "raster_step_p_mw": 0.5,
    "refine_step_p_mw": 0.1,
    "n_per_category": 2,
    "full_coverage": [],
}

# Test values only, not grid planning criteria
CONFIG = {
    "grid_code": "two-bus",
    "window": {"start_step": 1, "n_steps": 3},
    "limits": {
        "u_min_pu": 0.97,
        "u_max_pu": 1.02,
        "max_loading_percent": 100.0,
        "worsening_tolerance_u_pu": 1e-4,
        "worsening_tolerance_loading_percent": 0.1,
    },
    "capacity": {
        "connection_buses": [1],
        "cos_phi": 1.0,
        "p_max_mw": 8.0,
        "tolerance_p_mw": 0.05,
    },
}


def fake_evaluate(rejected=(), unknown=()):
    """Artificial course: admissible except inside the given open intervals."""

    def evaluate(p_mw):
        for low, high in unknown:
            if low < p_mw < high:
                return LimitCheck(False, None, None, "not_converged", None)
        for low, high in rejected:
            if low < p_mw < high:
                return LimitCheck(False, "bus", 1, "overvoltage", 1.06)
        return LimitCheck(True, None, None, "ok", None)

    return evaluate


@pytest.mark.parametrize(
    ("allowed", "kind", "status"),
    [
        (True, "ok", ADMISSIBLE),
        (False, "overload", INADMISSIBLE),
        (False, "undervoltage", INADMISSIBLE),
        (False, "not_converged", UNKNOWN),
        (False, "no_result", UNKNOWN),
        (False, "no_baseline", UNKNOWN),
    ],
)
def test_classify_probe(allowed, kind, status):
    assert classify_probe(LimitCheck(allowed, None, None, kind, None)) == status


def test_raster_points_include_both_ends():
    assert raster_points(1.0, 0.5) == [0.0, 0.5, 1.0]
    assert raster_points(1.0, 0.4) == [0.0, 0.4, 0.8, 1.0]
    with pytest.raises(ValueError):
        raster_points(1.0, 0.0)


@pytest.mark.parametrize(
    "values",
    [
        {"raster_step_p_mw": 0.0},
        {"refine_step_p_mw": 0.0},
        {"refine_step_p_mw": 0.5},
        {"n_per_category": 0},
    ],
)
def test_validate_settings_rejects_invalid_values(values):
    validate_settings(SETTINGS)
    with pytest.raises(ValueError):
        validate_settings(SETTINGS | values)


def test_allowed_rejected_allowed_is_a_physical_gap():
    probes = probe_case(fake_evaluate(rejected=[(1.2, 2.2)]), 4.0, SETTINGS, [1.2])
    result = assess_probes(probes, "physical_limit", 1.2, None)
    assert result["physical_gap"]
    assert not result["numerical_gap"]
    assert result["contradicts_capacity"] is False
    assert result["first_non_admissible_p_mw"] == pytest.approx(1.3)
    assert result["reentry_p_mw"] == pytest.approx(2.2)


def test_numerically_unknown_intermediate_point_is_a_numerical_gap():
    probes = probe_case(fake_evaluate(unknown=[(1.9, 2.1)]), 4.0, SETTINGS, [])
    result = assess_probes(probes, "search_limit", 4.0, None)
    assert result["numerical_gap"]
    assert not result["physical_gap"]
    assert result["contradicts_capacity"]


def test_a_single_limit_is_no_gap():
    evaluate = fake_evaluate(rejected=[(2.2, 99.0)])
    probes = probe_case(evaluate, 4.0, SETTINGS, [2.2, 2.25])
    result = assess_probes(probes, "physical_limit", 2.2, 2.25)
    assert not result["physical_gap"]
    assert not result["numerical_gap"]
    assert result["ends_reproduced"]
    assert not result["contradicts_capacity"]


def test_gap_narrower_than_the_raster_stays_undetected():
    """Documents the limit of the raster. It is not a proof."""
    probes = probe_case(fake_evaluate(rejected=[(1.1, 1.4)]), 4.0, SETTINGS, [])
    assert not assess_probes(probes, "search_limit", 4.0, None)["physical_gap"]


def test_interval_ends_are_probed_exactly_and_transitions_refined():
    settings = SETTINGS | {"refine_step_p_mw": 0.01}
    probes = probe_case(
        fake_evaluate(rejected=[(1.2, 99.0)]), 4.0, settings, [1.171875, 1.21875]
    )
    assert list(probes.p_mw) == sorted(probes.p_mw)
    assert probes.p_mw.is_unique
    ends = probes[probes.source == "interval_end"]
    assert list(ends.p_mw) == [1.171875, 1.21875]
    refined = probes[probes.source == "refine"]
    assert len(refined) > 0
    assert refined.p_mw.between(1.171875, 1.21875).all()


@pytest.mark.parametrize(
    ("status", "last", "first"),
    [("physical_limit", 2.5, 3.0), ("numerical_limit", 2.0, 2.5)],
)
def test_contradicting_interval_ends_are_reported(status, last, first):
    probes = probe_case(
        fake_evaluate(rejected=[(2.2, 99.0)]), 4.0, SETTINGS, [last, first]
    )
    assert not assess_probes(probes, status, last, first)["ends_reproduced"]


def make_table():
    """Bus 15 export: 6 steps of different kinds."""
    status = ["violated", "clean", "clean", "clean", "clean", "clean"]
    capacity = [None, 0.0, 1.0, 2.0, 3.0, 8.0]
    search = ["physical_limit"] * 5 + ["search_limit"]
    element = [3, 3, 3, 4, 3, None]
    return pd.DataFrame(
        {
            "bus": 15,
            "step": range(10, 16),
            "direction": "export",
            "baseline_status": status,
            "search_status": search,
            "absolute_capacity_mw": pd.array(capacity, dtype="float64"),
            "rejection_kind": pd.array(["overvoltage"] * 5 + [None], dtype="string"),
            "limit_element_type": pd.array(["bus"] * 5 + [None], dtype="string"),
            "limit_element_index": pd.array(element, dtype="Int64"),
            "n_failed_probes": 0,
        }
    )


def make_system():
    return pd.DataFrame(
        {"load_p_mw": [1, 2, 3, 4, 9, 5], "sgen_p_mw": [9, 1, 2, 3, 4, 5]},
        index=range(10, 16),
    )


def reasons_of(cases, category):
    return sorted(cases.step[cases.reasons.str.split(";").map(lambda r: category in r)])


def test_select_cases_covers_the_categories():
    cases = select_cases(make_table(), make_system(), SETTINGS, near_zero_mw=0.05)
    assert reasons_of(cases, "violated") == [10]
    assert reasons_of(cases, "near_zero") == [11]
    assert reasons_of(cases, "physical_limit") == [12, 14]
    assert reasons_of(cases, "search_limit") == [15]
    assert reasons_of(cases, "numerical") == []
    assert reasons_of(cases, "limit_element") == [10, 13]
    assert reasons_of(cases, "unremarkable") == [12, 13]
    assert reasons_of(cases, "high_load") == [14, 15]
    assert reasons_of(cases, "high_generation") == [10, 15]
    assert not cases.duplicated(["bus", "step", "direction"]).any()


def test_select_cases_takes_every_unavailable_step_if_configured():
    table = make_table()
    table.loc[2, "absolute_capacity_mw"] = 0.01
    settings = SETTINGS | {
        "n_per_category": 1,
        "full_coverage": [{"bus": 15, "direction": "export"}],
    }
    cases = select_cases(table, make_system(), settings, near_zero_mw=0.05)
    assert reasons_of(cases, "unavailable") == [10, 11, 12]


def test_select_cases_rejects_unknown_full_coverage():
    settings = SETTINGS | {"full_coverage": [{"bus": 99, "direction": "export"}]}
    with pytest.raises(ValueError):
        select_cases(make_table(), make_system(), settings, near_zero_mw=0.05)


def test_summarize_selection_shows_empty_categories():
    cases = select_cases(make_table(), make_system(), SETTINGS, near_zero_mw=0.05)
    summary = summarize_selection(cases).set_index("category")
    assert summary.n_cases["numerical"] == 0
    assert summary.n_cases["violated"] == 1


def test_system_totals_sums_all_elements():
    profiles = {
        ("load", "p_mw"): pd.DataFrame({0: [1.0, 2.0], 1: [3.0, 4.0]}),
        ("sgen", "p_mw"): pd.DataFrame({0: [5.0, 6.0]}),
    }
    totals = system_totals(profiles)
    assert list(totals.load_p_mw) == [4.0, 6.0]
    assert list(totals.sgen_p_mw) == [5.0, 6.0]


def test_summarize_findings_separates_band_kinds():
    cases = pd.DataFrame(
        {
            "bus": [15, 15],
            "direction": ["export", "export"],
            "band": ["absolute", "relative_diagnostic"],
            "n_probes": [10, 20],
            "physical_gap": [True, False],
            "numerical_gap": [False, False],
            "ends_reproduced": [True, False],
            "contradicts_capacity": [True, False],
        }
    )
    summary = summarize_findings(cases).set_index("band")
    assert summary.physical_gap["absolute"] == 1
    assert summary.not_reproduced["relative_diagnostic"] == 1
    assert summary.n_probes["relative_diagnostic"] == 20


def build_net(slack_u_pu=1.0):
    net = pp.create_empty_network()
    bus_1 = pp.create_bus(net, vn_kv=20.0)
    bus_2 = pp.create_bus(net, vn_kv=20.0)
    pp.create_ext_grid(net, bus_1, vm_pu=slack_u_pu)
    pp.create_line_from_parameters(
        net,
        bus_1,
        bus_2,
        length_km=10.0,
        r_ohm_per_km=0.2,
        x_ohm_per_km=0.4,
        c_nf_per_km=0.0,
        max_i_ka=0.3,
    )
    pp.create_load(net, bus_2, p_mw=0.0, q_mvar=0.0)
    pp.create_sgen(net, bus_2, p_mw=0.0, q_mvar=0.0)
    return net


def load_inputs():
    """Steps 1 to 3: clean, overvoltage, not converged."""
    profiles = {
        ("load", "p_mw"): pd.DataFrame({0: [0.0, 2.0, 0.0, 500.0]}),
        ("sgen", "p_mw"): pd.DataFrame({0: [0.0, 0.0, 5.0, 0.0]}),
    }
    time_axis = pd.Series(["00:00", "00:15", "00:30", "00:45"])
    return build_net(), profiles, time_axis


def test_run_gapcheck_documents_every_probe(tmp_path):
    run_dir = execute_run(CONFIG, load_inputs, tmp_path, tmp_path)
    out_dir = run_gapcheck(run_dir, load_inputs, SETTINGS, tmp_path)

    info = json.loads((out_dir / "gapcheck.json").read_text(encoding="utf-8"))
    cases = pd.read_csv(out_dir / "cases.csv")
    probes = pd.read_csv(out_dir / "probes.csv")
    stored = pd.read_parquet(run_dir / "capacity_bus_1.parquet")

    assert out_dir.parent == run_dir / "gapcheck"
    assert info["run_id"] == run_dir.name
    assert info["settings"] == SETTINGS
    assert info["n_probes"] == len(probes)
    assert set(cases.band) == {"absolute", "relative_diagnostic", "none"}
    assert set(probes.status) <= {ADMISSIBLE, INADMISSIBLE, UNKNOWN}
    assessed = cases[cases.band != "none"]
    assert assessed.ends_reproduced.astype(bool).all()
    assert (cases[cases.band == "none"].n_probes == 0).all()
    key = (stored.step == 1) & (stored.direction == "import")
    end = stored[key].p_last_allowed_mw.iloc[0]
    mine = probes[(probes.step == 1) & (probes.direction == "import")]
    assert (abs(mine.p_mw - end) < 1e-12).any()


def test_run_gapcheck_rejects_other_inputs(tmp_path):
    run_dir = execute_run(CONFIG, load_inputs, tmp_path, tmp_path)

    def other_inputs():
        _, profiles, time_axis = load_inputs()
        return build_net(slack_u_pu=1.01), profiles, time_axis

    with pytest.raises(ValueError):
        run_gapcheck(run_dir, other_inputs, SETTINGS, tmp_path)
    assert not (run_dir / "gapcheck").exists()
