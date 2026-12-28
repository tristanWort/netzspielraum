"""Tests for the limit check on a two-bus network.

Hand calculation
----------------
U1 = 20 kV (slack, 1.0 pu), 10 km line with r' = 0.2 and x' = 0.4 ohm/km,
so R = 2 ohm, X = 4 ohm, no shunt capacitance. Load P = 5 MW, Q = 0.

Approximation (longitudinal voltage drop):
    dU = (P*R + Q*X) / U1 = (5*2 + 0) / 20 = 0.5 kV  ->  U2 = 0.975 pu

Exact (U as line-to-line voltage in kV, P/Q three-phase in MW/Mvar):
    U2^4 + (2*(P*R + Q*X) - U1^2) * U2^2 + (P^2 + Q^2) * (R^2 + X^2) = 0
    U2^4 - 380 * U2^2 + 500 = 0
    U2^2 = (380 + sqrt(380^2 - 4*500)) / 2 = 378.680
    U2   = 19.4597 kV = 0.972985 pu

Current and loading (max_i_ka = 0.3):
    I = P / (sqrt(3) * U2) = 5 / (1.73205 * 19.4597) = 0.14834 kA  ->  49.45 %

Feed-in of 5 MW (P = -5):
    U2^4 - 420 * U2^2 + 500 = 0  ->  U2 = 20.4648 kV = 1.023238 pu
    I = 0.14106 kA  ->  47.02 %

Load of 5 MW + 2 Mvar inductive:
    U2^4 - 364 * U2^2 + 580 = 0  ->  U2 = 19.0368 kV = 0.951840 pu

Load at which u_min = 0.97 is reached (U2 = 19.4 kV in the equation above):
    20*P^2 + 1505.44*P - 8897.15 = 0  ->  P = 5.507 MW
"""

from pathlib import Path

import pandapower as pp
import pytest

from netzspielraum.grid import apply_time_step, load_config, load_network
from netzspielraum.solver import (
    NetState,
    check_against_baseline,
    check_limits,
    check_state,
    describe_scope,
    find_violations,
    solve_state,
)

CONFIG_PATH = Path(__file__).parents[1] / "config" / "demo.yaml"

# Test values only, not grid planning criteria
CONFIG = {
    "u_min_pu": 0.95,
    "u_max_pu": 1.05,
    "max_loading_percent": 100.0,
    "worsening_tolerance_u_pu": 1e-4,
    "worsening_tolerance_loading_percent": 0.1,
}


def build_two_bus_net(load_p_mw=0.0, load_q_mvar=0.0, sgen_p_mw=0.0):
    net = pp.create_empty_network()
    bus_1 = pp.create_bus(net, vn_kv=20.0)
    bus_2 = pp.create_bus(net, vn_kv=20.0)
    pp.create_ext_grid(net, bus_1, vm_pu=1.0)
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
    pp.create_load(net, bus_2, p_mw=load_p_mw, q_mvar=load_q_mvar)
    pp.create_sgen(net, bus_2, p_mw=sgen_p_mw, q_mvar=0.0)
    return net


@pytest.mark.parametrize(
    ("powers", "u_pu", "loading_percent"),
    [
        ({"load_p_mw": 5.0}, 0.972985, 49.45),
        ({"sgen_p_mw": 5.0}, 1.023238, 47.02),
    ],
)
def test_power_flow_matches_hand_calculation(powers, u_pu, loading_percent):
    """Also pins the sign convention of load and sgen."""
    net = build_two_bus_net(**powers)
    check_limits(net, CONFIG)
    assert net.res_bus.vm_pu.at[1] == pytest.approx(u_pu, abs=1e-5)
    actual_percent = net.res_line.loading_percent.at[0]
    assert actual_percent == pytest.approx(loading_percent, abs=0.02)


def test_positive_load_q_is_inductive():
    net = build_two_bus_net(load_p_mw=5.0, load_q_mvar=2.0)
    check_limits(net, CONFIG)
    assert net.res_bus.vm_pu.at[1] == pytest.approx(0.951840, abs=1e-5)


def test_allowed_state_reports_most_utilised_element():
    result = check_limits(build_two_bus_net(load_p_mw=5.0), CONFIG)
    # Voltage: (1 - 0.973) / 0.05 = 0.54 > line: 0.49
    assert result.allowed
    assert (result.element_type, result.element_index) == ("bus", 1)
    assert result.kind == "undervoltage"


@pytest.mark.parametrize(
    ("powers", "limits", "element", "kind", "value"),
    [
        ({"load_p_mw": 5.0}, {"u_min_pu": 0.98}, ("bus", 1), "undervoltage", 0.972985),
        ({"sgen_p_mw": 5.0}, {"u_max_pu": 1.02}, ("bus", 1), "overvoltage", 1.023238),
        (
            {"load_p_mw": 5.0},
            {"max_loading_percent": 40.0},
            ("line", 0),
            "overload",
            49.45,
        ),
    ],
)
def test_violation(powers, limits, element, kind, value):
    result = check_limits(build_two_bus_net(**powers), CONFIG | limits)
    assert not result.allowed
    assert (result.element_type, result.element_index) == element
    assert result.kind == kind
    assert result.value == pytest.approx(value, rel=5e-4)


@pytest.mark.parametrize(("load_p_mw", "allowed"), [(5.45, True), (5.56, False)])
def test_counter_check_around_voltage_limit(load_p_mw, allowed):
    net = build_two_bus_net(load_p_mw=load_p_mw)
    result = check_limits(net, CONFIG | {"u_min_pu": 0.97})
    assert result.allowed is allowed


def test_not_converged_is_never_allowed():
    result = check_limits(build_two_bus_net(load_p_mw=500.0), CONFIG)
    assert not result.allowed
    assert result.kind == "not_converged"


def test_unsupplied_bus_is_not_allowed():
    net = build_two_bus_net(load_p_mw=1.0)
    bus_3 = pp.create_bus(net, vn_kv=20.0)
    result = check_limits(net, CONFIG)
    assert not result.allowed
    assert (result.element_type, result.element_index) == ("bus", bus_3)
    assert result.kind == "no_result"


def test_trafo_overload_is_detected():
    net = pp.create_empty_network()
    hv_bus = pp.create_bus(net, vn_kv=110.0)
    lv_bus = pp.create_bus(net, vn_kv=20.0)
    pp.create_ext_grid(net, hv_bus, vm_pu=1.0)
    pp.create_transformer_from_parameters(
        net,
        hv_bus,
        lv_bus,
        sn_mva=10.0,
        vn_hv_kv=110.0,
        vn_lv_kv=20.0,
        vkr_percent=0.5,
        vk_percent=10.0,
        pfe_kw=0.0,
        i0_percent=0.0,
    )
    pp.create_load(net, lv_bus, p_mw=5.0, q_mvar=0.0)
    # Rough hand estimate: 5 MW / 10 MVA = 50 %, i.e. above 40 %
    result = check_limits(net, CONFIG | {"max_loading_percent": 40.0})
    assert not result.allowed
    assert (result.element_type, result.element_index) == ("trafo", 0)
    assert result.value == pytest.approx(50.0, abs=2.0)


@pytest.mark.parametrize(
    "limits",
    [{"u_min_pu": 1.0}, {"u_max_pu": 0.99}, {"max_loading_percent": 0.0}],
)
def test_invalid_config_raises(limits):
    with pytest.raises(ValueError):
        check_limits(build_two_bus_net(), CONFIG | limits)


def test_missing_limit_raises():
    with pytest.raises(KeyError):
        check_limits(build_two_bus_net(), {"u_min_pu": 0.95, "u_max_pu": 1.05})


def add_power(net, load_p_mw=0.0, sgen_p_mw=0.0):
    """Stand-in for the new plant: change the power at bus 2."""
    net.load.loc[0, "p_mw"] += load_p_mw
    net.sgen.loc[0, "p_mw"] += sgen_p_mw


def test_solve_state_keeps_a_copy_of_the_results():
    net = build_two_bus_net(load_p_mw=5.0)
    state = solve_state(net)
    add_power(net, load_p_mw=2.0)
    solve_state(net)
    assert state.failure is None
    assert state.u_pu[1] == pytest.approx(0.972985, abs=1e-5)
    assert state.loading_percent[("line", 0)] == pytest.approx(49.45, abs=0.02)


def test_check_state_matches_check_limits():
    net = build_two_bus_net(sgen_p_mw=5.0)
    limits = CONFIG | {"u_max_pu": 1.02}
    assert check_state(solve_state(net), limits) == check_limits(net, limits)


def test_missing_branch_result_is_not_allowed(monkeypatch):
    real_runpp = pp.runpp

    def runpp_without_line_result(net):
        real_runpp(net)
        net.res_line.loc[0, "loading_percent"] = float("nan")

    monkeypatch.setattr(pp, "runpp", runpp_without_line_result)
    result = check_limits(build_two_bus_net(load_p_mw=1.0), CONFIG)
    assert not result.allowed
    assert (result.element_type, result.element_index) == ("line", 0)
    assert result.kind == "no_result"


# Base case with 5 MW feed-in: u = 1.023238 pu, so u_max = 1.02 is violated.
# 0.005 MW more raise u by about 0.005 * 2 / 400 = 0.000025 pu.
# 20 MW load turn it into 15 MW demand: u = 0.903 pu.
@pytest.mark.parametrize(
    ("added", "allowed", "kind"),
    [
        ({}, True, "ok"),
        ({"load_p_mw": 2.0}, True, "ok"),
        ({"sgen_p_mw": 0.005}, True, "ok"),
        ({"sgen_p_mw": 0.1}, False, "overvoltage"),
        ({"load_p_mw": 20.0}, False, "undervoltage"),
    ],
)
def test_against_baseline_with_overvoltage(added, allowed, kind):
    limits = CONFIG | {"u_max_pu": 1.02}
    net = build_two_bus_net(sgen_p_mw=5.0)
    baseline = solve_state(net)
    add_power(net, **added)
    result = check_against_baseline(net, baseline, limits)
    assert result.allowed is allowed
    assert result.kind == kind


@pytest.mark.parametrize(
    ("added", "allowed"), [({"sgen_p_mw": 1.0}, True), ({"load_p_mw": 1.0}, False)]
)
def test_against_baseline_with_overload(added, allowed):
    limits = CONFIG | {"max_loading_percent": 40.0}
    net = build_two_bus_net(load_p_mw=5.0)
    baseline = solve_state(net)
    add_power(net, **added)
    result = check_against_baseline(net, baseline, limits)
    assert result.allowed is allowed
    if not allowed:
        assert (result.element_type, result.element_index) == ("line", 0)
        assert result.kind == "overload"


@pytest.mark.parametrize(("load_p_mw", "allowed"), [(5.45, True), (5.56, False)])
def test_against_clean_baseline_uses_the_limit(load_p_mw, allowed):
    net = build_two_bus_net()
    baseline = solve_state(net)
    add_power(net, load_p_mw=load_p_mw)
    result = check_against_baseline(net, baseline, CONFIG | {"u_min_pu": 0.97})
    assert result.allowed is allowed


def test_against_baseline_not_converged():
    net = build_two_bus_net()
    baseline = solve_state(net)
    add_power(net, load_p_mw=500.0)
    result = check_against_baseline(net, baseline, CONFIG)
    assert not result.allowed
    assert result.kind == "not_converged"


def test_failed_baseline_is_never_allowed():
    net = build_two_bus_net(load_p_mw=500.0)
    baseline = solve_state(net)
    add_power(net, load_p_mw=-499.0)
    result = check_against_baseline(net, baseline, CONFIG)
    assert not result.allowed
    assert result.kind == "no_baseline"


def test_negative_tolerance_raises():
    net = build_two_bus_net()
    limits = CONFIG | {"worsening_tolerance_u_pu": -1.0}
    with pytest.raises(ValueError):
        check_against_baseline(net, solve_state(net), limits)


def test_find_violations_lists_every_violation():
    state = NetState(
        {0: 1.0, 1: 1.07, 2: 0.93}, {("line", 0): 120.0, ("trafo", 0): 90.0}
    )
    found = find_violations(state, CONFIG)
    assert [(v.element_type, v.element_index, v.kind) for v in found] == [
        ("bus", 1, "overvoltage"),
        ("bus", 2, "undervoltage"),
        ("line", 0, "overload"),
    ]
    assert [v.value for v in found] == [1.07, 0.93, 120.0]
    assert [v.threshold for v in found] == [1.05, 0.95, 100.0]
    assert [v.unit for v in found] == ["u_pu", "u_pu", "loading_percent"]
    for violation in found:
        assert violation.base_value is None
        assert violation.tolerance is None
        assert not violation.admissible


def test_find_violations_marks_tolerated_and_new_violations():
    baseline = NetState({1: 1.06, 2: 1.04}, {("line", 0): 110.0})
    state = NetState({1: 1.06005, 2: 1.06}, {("line", 0): 110.5})
    tolerated, new, worsened = find_violations(state, CONFIG, baseline)

    assert tolerated.admissible
    assert (tolerated.base_value, tolerated.tolerance) == (1.06, 1e-4)
    assert not new.admissible
    assert (new.base_value, new.tolerance) == (1.04, None)
    assert not worsened.admissible
    assert (worsened.base_value, worsened.tolerance) == (110.0, 0.1)


def test_change_from_overvoltage_to_undervoltage_is_new():
    (violation,) = find_violations(
        NetState({1: 0.90}, {}), CONFIG, NetState({1: 1.06}, {})
    )
    assert violation.kind == "undervoltage"
    assert violation.tolerance is None
    assert not violation.admissible


def test_check_state_keeps_the_full_list():
    limits = CONFIG | {"u_max_pu": 1.02, "max_loading_percent": 40.0}
    result = check_limits(build_two_bus_net(sgen_p_mw=5.0), limits)
    assert [v.kind for v in result.violations] == ["overvoltage", "overload"]


def test_check_against_baseline_keeps_tolerated_violations():
    limits = CONFIG | {"u_max_pu": 1.02}
    net = build_two_bus_net(sgen_p_mw=5.0)
    baseline = solve_state(net)
    add_power(net, sgen_p_mw=0.005)
    result = check_against_baseline(net, baseline, limits)
    assert result.allowed
    (violation,) = result.violations
    assert violation.admissible
    assert violation.base_value == pytest.approx(1.023238, abs=1e-5)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("key", list(CONFIG))
def test_non_finite_config_value_raises(key, bad):
    net = build_two_bus_net()
    baseline = solve_state(net)
    with pytest.raises(ValueError):
        check_against_baseline(net, baseline, CONFIG | {key: bad})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    ("table", "column", "element_type"),
    [("res_bus", "vm_pu", "bus"), ("res_line", "loading_percent", "line")],
)
def test_non_finite_result_is_not_allowed(
    monkeypatch, table, column, element_type, bad
):
    real_runpp = pp.runpp

    def runpp_with_bad_result(net):
        real_runpp(net)
        net[table].loc[0, column] = bad

    monkeypatch.setattr(pp, "runpp", runpp_with_bad_result)
    result = check_limits(build_two_bus_net(load_p_mw=1.0), CONFIG)
    assert not result.allowed
    assert (result.element_type, result.element_index) == (element_type, 0)
    assert result.kind == "no_result"


def test_empty_state_is_never_allowed():
    result = check_state(NetState({}, {}), CONFIG)
    assert not result.allowed
    assert result.kind == "no_result"


def test_describe_scope_counts_in_service_elements():
    net = build_two_bus_net()
    assert describe_scope(net) == {
        "bus": {20.0: 2},
        "line": 1,
        "trafo": 0,
        "trafo3w": 0,
    }
    net.line.loc[0, "in_service"] = False
    assert describe_scope(net)["line"] == 0


def test_unchecked_branch_type_raises():
    net = build_two_bus_net()
    pp.create_impedance(net, 0, 1, rft_pu=0.01, xft_pu=0.01, sn_mva=10.0)
    with pytest.raises(ValueError):
        solve_state(net)


def test_simbench_grid_is_fully_in_scope():
    config = load_config(CONFIG_PATH)
    net, profiles = load_network(config["grid_code"])
    apply_time_step(net, profiles, config["window"]["start_step"])
    state = solve_state(net)
    scope = describe_scope(net)
    assert state.failure is None
    assert len(state.u_pu) == sum(scope["bus"].values())
    branches = scope["line"] + scope["trafo"] + scope["trafo3w"]
    assert len(state.loading_percent) == branches


# Restriction of the voltage check to selected nominal voltage levels
MV_ONLY = CONFIG | {"u_check_vn_kv": [20.0]}


def build_hv_mv_net(slack_u_pu=1.0, vn_hv_kv=110.0, load_p_mw=0.0):
    """110 kV slack bus and 20 kV bus. vn_hv_kv shifts the MV voltage."""
    net = pp.create_empty_network()
    hv_bus = pp.create_bus(net, vn_kv=110.0)
    mv_bus = pp.create_bus(net, vn_kv=20.0)
    pp.create_ext_grid(net, hv_bus, vm_pu=slack_u_pu)
    pp.create_transformer_from_parameters(
        net,
        hv_bus,
        mv_bus,
        sn_mva=10.0,
        vn_hv_kv=vn_hv_kv,
        vn_lv_kv=20.0,
        vkr_percent=0.5,
        vk_percent=10.0,
        pfe_kw=0.0,
        i0_percent=0.0,
    )
    pp.create_load(net, mv_bus, p_mw=load_p_mw, q_mvar=0.0)
    return net


def test_solve_state_records_nominal_voltages():
    assert solve_state(build_hv_mv_net()).vn_kv == {0: 110.0, 1: 20.0}


def test_violation_only_at_excluded_hv_bus_is_ignored():
    # HV 1.08 pu, MV about 1.02 pu
    net = build_hv_mv_net(slack_u_pu=1.08, vn_hv_kv=116.6)
    everything = check_limits(net, CONFIG)
    assert not everything.allowed
    assert (everything.element_type, everything.element_index) == ("bus", 0)

    result = check_limits(net, MV_ONLY)
    assert result.allowed
    assert result.violations == ()
    assert (result.element_type, result.element_index) != ("bus", 0)


def test_mv_violation_is_still_detected():
    # HV 1.0 pu, MV about 1.07 pu
    result = check_limits(build_hv_mv_net(vn_hv_kv=103.0), MV_ONLY)
    assert not result.allowed
    assert (result.element_type, result.element_index) == ("bus", 1)
    assert result.kind == "overvoltage"


def test_trafo_to_excluded_level_is_still_checked():
    net = build_hv_mv_net(load_p_mw=5.0)
    result = check_limits(net, MV_ONLY | {"max_loading_percent": 40.0})
    assert not result.allowed
    assert (result.element_type, result.element_index) == ("trafo", 0)


def test_line_overload_is_still_detected_with_voltage_selection():
    net = build_two_bus_net(load_p_mw=5.0)
    result = check_limits(net, MV_ONLY | {"max_loading_percent": 40.0})
    assert (result.element_type, result.kind) == ("line", "overload")


def test_failed_power_flow_is_not_allowed_with_voltage_selection():
    result = check_limits(build_two_bus_net(load_p_mw=500.0), MV_ONLY)
    assert not result.allowed
    assert result.kind == "not_converged"


def test_missing_result_at_excluded_bus_is_still_reported():
    net = build_two_bus_net(load_p_mw=1.0)
    extra = pp.create_bus(net, vn_kv=110.0)  # unsupplied
    result = check_limits(net, MV_ONLY)
    assert not result.allowed
    assert (result.element_index, result.kind) == (extra, "no_result")


@pytest.mark.parametrize("levels", [[], [10.0], [20.0, 10.0]])
def test_selection_without_matching_bus_raises(levels):
    net = build_two_bus_net()
    baseline = solve_state(net)
    limits = CONFIG | {"u_check_vn_kv": levels}
    with pytest.raises(ValueError):
        check_state(baseline, limits)
    with pytest.raises(ValueError):
        check_against_baseline(net, baseline, limits)


def test_selection_needs_the_nominal_voltage_of_every_bus():
    with pytest.raises(ValueError):
        check_state(NetState({1: 1.0}, {}), MV_ONLY)


def test_baseline_comparison_uses_the_same_selection():
    levels = {0: 110.0, 1: 20.0}
    baseline = NetState({0: 1.0, 1: 1.0}, {}, vn_kv=levels)
    state = NetState({0: 1.08, 1: 1.06}, {}, vn_kv=levels)
    assert [v.element_index for v in find_violations(state, CONFIG, baseline)] == [0, 1]
    selected = find_violations(state, MV_ONLY, baseline)
    assert [v.element_index for v in selected] == [1]


def test_check_against_baseline_ignores_excluded_bus():
    # A higher slack voltage raises both buses, only the HV bus leaves the band
    net = build_hv_mv_net(slack_u_pu=1.04, vn_hv_kv=116.6)
    baseline = solve_state(net)
    net.ext_grid.loc[0, "vm_pu"] = 1.08
    assert not check_against_baseline(net, baseline, CONFIG).allowed
    assert check_against_baseline(net, baseline, MV_ONLY).allowed


def test_describe_scope_reports_selected_and_excluded_buses():
    scope = describe_scope(build_hv_mv_net(), MV_ONLY)
    assert scope["bus"] == {20.0: 1}
    assert scope["bus_excluded"] == {110.0: 1}
    assert scope["trafo"] == 1
    with pytest.raises(ValueError):
        describe_scope(build_hv_mv_net(), CONFIG | {"u_check_vn_kv": [10.0]})


def test_simbench_voltage_selection_excludes_the_hv_bus():
    config = load_config(CONFIG_PATH)
    net, profiles = load_network(config["grid_code"])
    apply_time_step(net, profiles, config["window"]["start_step"])
    state = solve_state(net)
    scope = describe_scope(net, config["limits"])
    assert set(scope["bus"]) == set(config["limits"]["u_check_vn_kv"])
    assert 110.0 in scope["bus_excluded"]
    assert check_state(state, config["limits"]).kind != "no_result"
