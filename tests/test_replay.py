"""Tests for counter checks on the effective inputs of a stored run."""

from dataclasses import replace

import pandapower as pp
import pandas as pd
import pytest

from netzspielraum.gapcheck import run_gapcheck
from netzspielraum.replay import (
    load_run_inputs,
    recheck_tolerance,
    scenario_from_record,
)
from netzspielraum.runner import execute_run
from netzspielraum.scenarios import Scenario

# Test values only, not grid planning criteria
CONFIG = {
    "grid_code": "two-bus",
    "window": {"start_step": 1, "n_steps": 3},
    "limits": {
        "u_min_pu": 0.97,
        "u_max_pu": 1.02,
        "max_loading_percent": 100.0,
        "worsening_tolerance_u_pu": 0.01,  # large, so that it has an effect
        "worsening_tolerance_loading_percent": 0.1,
    },
    "capacity": {
        "connection_buses": [1],
        "cos_phi": 1.0,
        "p_max_mw": 8.0,
        "tolerance_p_mw": 0.05,
    },
}
UNDEREXCITED = Scenario("C", 1.0, 0.95, 0.001)
SETTINGS = {
    "raster_step_p_mw": 0.5,
    "refine_step_p_mw": 0.1,
    "n_per_category": 2,
    "full_coverage": [],
}


def load_inputs(grid_code, length_km=10.0):
    """Steps 1 to 3: clean, overvoltage, not converged."""
    assert grid_code == "two-bus"
    net = pp.create_empty_network()
    bus_1 = pp.create_bus(net, vn_kv=20.0)
    bus_2 = pp.create_bus(net, vn_kv=20.0)
    pp.create_ext_grid(net, bus_1, vm_pu=1.0)
    pp.create_line_from_parameters(
        net,
        bus_1,
        bus_2,
        length_km=length_km,
        r_ohm_per_km=0.2,
        x_ohm_per_km=0.4,
        c_nf_per_km=0.0,
        max_i_ka=0.3,
    )
    pp.create_load(net, bus_2, p_mw=0.0, q_mvar=0.0)
    pp.create_sgen(net, bus_2, p_mw=0.0, q_mvar=0.0)
    profiles = {
        ("load", "p_mw"): pd.DataFrame({0: [0.0, 2.0, 0.0, 500.0]}),
        ("sgen", "p_mw"): pd.DataFrame({0: [0.0, 0.0, 5.0, 0.0]}),
    }
    time_axis = pd.Series(["00:00", "00:15", "00:30", "00:45"])
    return net, profiles, time_axis


def make_run(tmp_path, scenario=None):
    return execute_run(
        CONFIG, lambda: load_inputs("two-bus"), tmp_path, tmp_path, scenario
    )


def test_scenario_from_record_restores_the_scenario():
    record = {"name": "C", "assumptions": UNDEREXCITED.assumptions}
    record["fingerprint"] = UNDEREXCITED.fingerprint
    assert scenario_from_record(record) == UNDEREXCITED


def test_scenario_from_record_rejects_changed_assumptions():
    record = {
        "name": "C",
        "fingerprint": UNDEREXCITED.fingerprint,
        "assumptions": UNDEREXCITED.assumptions | {"sgen_cos_phi": 0.9},
    }
    with pytest.raises(ValueError):
        scenario_from_record(record)


@pytest.mark.parametrize("scenario", [None, UNDEREXCITED])
def test_load_run_inputs_reproduces_the_effective_inputs(tmp_path, scenario):
    inputs = load_run_inputs(make_run(tmp_path, scenario), load_inputs)
    assert inputs.scenario == scenario
    assert (("sgen", "q_mvar") in inputs.profiles) == (scenario is not None)


def test_load_run_inputs_rejects_a_changed_grid(tmp_path):
    run_dir = make_run(tmp_path)
    with pytest.raises(ValueError, match="baseline_id"):
        load_run_inputs(run_dir, lambda code: load_inputs(code, length_km=11.0))


def test_band_check_accepts_a_scenario_run(tmp_path):
    run_dir = make_run(tmp_path, UNDEREXCITED)
    inputs = load_run_inputs(run_dir, load_inputs)
    out_dir = run_gapcheck(
        run_dir,
        lambda: (inputs.net, inputs.profiles, inputs.time_axis),
        SETTINGS,
        tmp_path,
    )
    assert (out_dir / "cases.csv").exists()


def test_recheck_tolerance_scales_only_the_voltage_tolerance(tmp_path):
    inputs = load_run_inputs(make_run(tmp_path), load_inputs)
    n_sgen = len(inputs.net.sgen)
    result = recheck_tolerance(inputs, 1, (0.0, 0.5, 1.0))

    assert set(result.step) == {2}
    assert list(result.tolerance_u_pu) == pytest.approx([0.0, 0.005, 0.01])
    capacity = result.capacity_mw.tolist()
    assert capacity[0] == 0.0
    assert 0.0 < capacity[1] < capacity[2]
    assert capacity[2] == pytest.approx(result.stored_capacity_mw.iloc[2])
    assert len(inputs.net.sgen) == n_sgen  # no connection left behind


def test_recheck_tolerance_rejects_a_contradiction_with_the_run(tmp_path):
    inputs = load_run_inputs(make_run(tmp_path), load_inputs)
    table = inputs.run.table.copy()
    table["relative_capacity_mw"] = table.relative_capacity_mw + 1.0
    changed = replace(inputs, run=replace(inputs.run, table=table))
    with pytest.raises(ValueError):
        recheck_tolerance(changed, 1, (1.0,))


def test_recheck_tolerance_without_violated_steps_is_empty(tmp_path):
    scenario = Scenario("B", 0.99, 1.0, 0.001)
    inputs = load_run_inputs(make_run(tmp_path, scenario), load_inputs)
    result = recheck_tolerance(inputs, 1, (1.0,))
    assert result.empty
    assert "capacity_mw" in result.columns
