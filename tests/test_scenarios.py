"""Tests for the operating scenarios."""

import math
from pathlib import Path

import pandapower as pp
import pandas as pd
import pytest

from netzspielraum.capacity import add_connection
from netzspielraum.grid import (
    apply_time_step,
    load_config,
    load_network,
    slice_profiles,
)
from netzspielraum.manifest import compute_baseline_identity
from netzspielraum.scenarios import Scenario, materialize_scenario, read_scenarios
from netzspielraum.solver import solve_state

CONFIG_DIR = Path(__file__).parents[1] / "config"

REFERENCE = Scenario("A", 1.025, 1.0, 0.001)
LOWER_VOLTAGE = Scenario("B", 1.015, 1.0, 0.001)
UNDEREXCITED = Scenario("C", 1.025, 0.95, 0.001)
Q_PER_P = math.tan(math.acos(0.95))

# sgen 0 generates, sgen 1 is out of service, sgen 2 has no profile
P_MW = [2.0, 0.0, -0.0005, -0.2]
TIME_AXIS = pd.Series(["00:00", "00:15", "00:30", "00:45"])


def build_inputs():
    net = pp.create_empty_network()
    bus_1 = pp.create_bus(net, vn_kv=20.0)
    bus_2 = pp.create_bus(net, vn_kv=20.0)
    pp.create_ext_grid(net, bus_1, vm_pu=1.025)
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
    for _ in range(3):
        pp.create_sgen(net, bus_2, p_mw=0.0, q_mvar=0.0)
    net.sgen.loc[1, "in_service"] = False
    profiles = {
        ("load", "p_mw"): pd.DataFrame({0: [1.0] * 4}),
        ("sgen", "p_mw"): pd.DataFrame({0: P_MW, 1: [1.0] * 4}),
    }
    return net, profiles


def solve_steps(net, profiles):
    states = []
    for step in profiles[("load", "p_mw")].index:
        apply_time_step(net, profiles, step)
        states.append(solve_state(net))
    return states


def assert_same_states(first, second):
    for a, b in zip(first, second, strict=True):
        assert a.failure == b.failure
        assert a.u_pu == pytest.approx(b.u_pu, abs=1e-9)
        assert a.loading_percent == pytest.approx(b.loading_percent, abs=1e-6)


def baseline_id(scenario):
    result = materialize_scenario(*build_inputs(), scenario)
    identity = compute_baseline_identity(result.net, result.profiles, TIME_AXIS)
    return identity.baseline_id


def test_read_scenarios_matches_the_agreed_variants():
    scenarios = read_scenarios(load_config(CONFIG_DIR / "scenarios.yaml"))
    found = {
        name: (s.ext_grid_vm_pu, s.sgen_cos_phi) for name, s in scenarios.items()
    }
    assert found == {"A": (1.025, 1.0), "B": (1.015, 1.0), "C": (1.025, 0.95)}


@pytest.mark.parametrize(
    "values",
    [
        {"ext_grid_vm_pu": 0.0},
        {"ext_grid_vm_pu": float("nan")},
        {"sgen_cos_phi": 0.0},
        {"sgen_cos_phi": 1.1},
        {"noise_tolerance_p_mw": -1.0},
    ],
)
def test_invalid_scenario_raises(values):
    arguments = {
        "name": "X",
        "ext_grid_vm_pu": 1.0,
        "sgen_cos_phi": 1.0,
        "noise_tolerance_p_mw": 0.001,
    }
    with pytest.raises(ValueError):
        Scenario(**(arguments | values))


def test_scenario_id_is_readable_and_depends_on_the_assumptions():
    assert REFERENCE.scenario_id == f"A-{REFERENCE.fingerprint[:8]}"
    assert len(REFERENCE.fingerprint) == 64
    renamed = Scenario("other", 1.025, 1.0, 0.001)
    assert renamed.fingerprint == REFERENCE.fingerprint
    ids = {s.fingerprint for s in (REFERENCE, LOWER_VOLTAGE, UNDEREXCITED)}
    assert len(ids) == 3


def test_reference_reproduces_the_unchanged_inputs():
    result = materialize_scenario(*build_inputs(), REFERENCE)
    assert_same_states(
        solve_steps(result.net, result.profiles), solve_steps(*build_inputs())
    )


def test_voltage_scenario_changes_only_the_external_grid():
    net, profiles = build_inputs()
    result = materialize_scenario(net, profiles, LOWER_VOLTAGE)
    assert list(result.net.ext_grid.vm_pu) == [1.015]
    pd.testing.assert_frame_equal(result.net.sgen, net.sgen)
    pd.testing.assert_frame_equal(result.net.load, net.load)
    for key in profiles:
        pd.testing.assert_frame_equal(result.profiles[key], profiles[key])
    assert (result.profiles[("sgen", "q_mvar")] == 0.0).all().all()


def test_reactive_scenario_absorbs_with_positive_feed_in_only():
    net, profiles = build_inputs()
    result = materialize_scenario(net, profiles, UNDEREXCITED)
    q_mvar = result.profiles[("sgen", "q_mvar")]
    assert result.sgen_indices == (0,)
    assert list(q_mvar.columns) == [0]
    assert list(q_mvar[0]) == pytest.approx([-2.0 * Q_PER_P, 0.0, 0.0, 0.0])
    pd.testing.assert_frame_equal(
        result.profiles[("sgen", "p_mw")], profiles[("sgen", "p_mw")]
    )
    assert list(result.net.ext_grid.vm_pu) == [1.025]


def test_reactive_scenario_lowers_the_voltage_at_feed_in():
    absorbing = materialize_scenario(*build_inputs(), UNDEREXCITED)
    reference = materialize_scenario(*build_inputs(), REFERENCE)
    low = solve_steps(absorbing.net, absorbing.profiles)[0]
    high = solve_steps(reference.net, reference.profiles)[0]
    assert low.u_pu[1] < high.u_pu[1]


def test_only_negative_power_beyond_the_noise_tolerance_is_flagged():
    result = materialize_scenario(*build_inputs(), UNDEREXCITED)
    assert result.flagged.to_dict("records") == [
        {"step": 3, "sgen": 0, "p_mw": -0.2}
    ]


def test_existing_reactive_profile_of_other_elements_is_kept():
    net, profiles = build_inputs()
    profiles[("sgen", "q_mvar")] = pd.DataFrame({0: [0.3] * 4, 2: [0.1] * 4})
    result = materialize_scenario(net, profiles, UNDEREXCITED)
    q_mvar = result.profiles[("sgen", "q_mvar")]
    assert list(q_mvar[2]) == [0.1] * 4
    assert q_mvar[0].iloc[0] == pytest.approx(-2.0 * Q_PER_P)
    assert list(profiles[("sgen", "q_mvar")][0]) == [0.3] * 4


def test_source_inputs_stay_unchanged():
    net, profiles = build_inputs()
    materialize_scenario(net, profiles, Scenario("X", 1.0, 0.9, 0.001))
    expected_net, expected_profiles = build_inputs()
    pd.testing.assert_frame_equal(net.ext_grid, expected_net.ext_grid)
    pd.testing.assert_frame_equal(net.sgen, expected_net.sgen)
    assert profiles.keys() == expected_profiles.keys()
    for key in profiles:
        pd.testing.assert_frame_equal(profiles[key], expected_profiles[key])


def test_new_connection_keeps_its_own_reactive_power():
    result = materialize_scenario(*build_inputs(), UNDEREXCITED)
    window = slice_profiles(result.profiles, start_step=0, n_steps=2)
    connection = add_connection(result.net, bus=1)
    apply_time_step(result.net, window, 0)
    assert connection.sgen_index not in result.sgen_indices
    assert result.net.sgen.q_mvar.at[connection.sgen_index] == 0.0
    assert result.net.sgen.q_mvar.at[0] == pytest.approx(-2.0 * Q_PER_P)


def test_baseline_id_follows_the_physical_inputs_not_the_label():
    assert baseline_id(REFERENCE) == baseline_id(Scenario("x", 1.025, 1.0, 0.001))
    ids = {baseline_id(s) for s in (REFERENCE, LOWER_VOLTAGE, UNDEREXCITED)}
    assert len(ids) == 3


def test_missing_external_grid_raises():
    net, profiles = build_inputs()
    net.ext_grid.loc[0, "in_service"] = False
    with pytest.raises(ValueError):
        materialize_scenario(net, profiles, REFERENCE)


def test_missing_active_power_raises():
    net, profiles = build_inputs()
    profiles[("sgen", "p_mw")].iloc[1, 0] = float("nan")
    with pytest.raises(ValueError):
        materialize_scenario(net, profiles, REFERENCE)


def test_simbench_reference_reproduces_the_unchanged_grid():
    config = load_config(CONFIG_DIR / "demo.yaml")
    reference = read_scenarios(load_config(CONFIG_DIR / "scenarios.yaml"))["A"]
    net, profiles = load_network(config["grid_code"])
    result = materialize_scenario(net, profiles, reference)
    start = config["window"]["start_step"]
    # night, morning, noon and evening of the first day of the window
    for step in (start, start + 28, start + 48, start + 76):
        apply_time_step(net, profiles, step)
        apply_time_step(result.net, result.profiles, step)
        assert_same_states([solve_state(result.net)], [solve_state(net)])
    assert result.sgen_indices
    assert result.flagged.empty
