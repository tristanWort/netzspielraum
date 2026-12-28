"""Tests for the capacity search on a two-bus network.

Hand calculation (same network as in test_solver.py)
----------------------------------------------------
U1 = 20 kV, R = 2 ohm, X = 4 ohm, cos phi = 1.

Import until u_min = 0.97 pu (U2 = 19.4 kV):
    20*P^2 + 1505.44*P - 8897.15 = 0  ->  P = 5.507 MW
Export until u_max = 1.02 pu (U2 = 20.4 kV):
    20*P^2 - 1664.64*P + 6725.15 = 0  ->  P = 4.258 MW
Import until the line reaches 40 % (I = 0.12 kA):
    U2 = 19.567 kV  ->  P = sqrt(3) * U2 * I = 4.067 MW
Base case with 5 MW feed-in (u = 1.0232 pu), import until u_min = 0.95 pu:
    net demand 8.70 MW  ->  P = 13.70 MW
"""

from pathlib import Path

import pandapower as pp
import pandas as pd
import pytest

from netzspielraum import capacity
from netzspielraum.capacity import (
    add_connection,
    classify_baseline,
    describe_limit,
    find_capacity,
    run_capacity,
    set_connection_power,
)
from netzspielraum.grid import apply_time_step, load_config, load_network
from netzspielraum.solver import (
    LimitCheck,
    NetState,
    check_against_baseline,
    solve_state,
)

CONFIG_PATH = Path(__file__).parents[1] / "config" / "demo.yaml"

# Test values only, not grid planning criteria
CONFIG = {
    "limits": {
        "u_min_pu": 0.97,
        "u_max_pu": 1.02,
        "max_loading_percent": 100.0,
        "worsening_tolerance_u_pu": 1e-4,
        "worsening_tolerance_loading_percent": 0.1,
    },
    "capacity": {"cos_phi": 1.0, "p_max_mw": 20.0, "tolerance_p_mw": 0.05},
}


def with_values(section, **values):
    return CONFIG | {section: CONFIG[section] | values}


def build_net(load_p_mw=0.0, sgen_p_mw=0.0):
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
    pp.create_load(net, bus_2, p_mw=load_p_mw, q_mvar=0.0)
    pp.create_sgen(net, bus_2, p_mw=sgen_p_mw, q_mvar=0.0)
    return net


def search(net, direction, config=CONFIG):
    connection = add_connection(net, bus=1)
    baseline = solve_state(net)
    return find_capacity(net, connection, direction, baseline, config)


def test_add_connection_does_not_change_the_base_case():
    net = build_net(load_p_mw=2.0)
    before = solve_state(net)
    connection = add_connection(net, bus=1)
    after = solve_state(net)
    assert after.u_pu == pytest.approx(before.u_pu)
    assert after.loading_percent == pytest.approx(before.loading_percent)
    assert net.load.bus.at[connection.load_index] == 1
    assert net.sgen.bus.at[connection.sgen_index] == 1


@pytest.mark.parametrize(
    ("direction", "load", "sgen"),
    [
        ("import", (4.0, 1.314736), (0.0, 0.0)),
        ("export", (0.0, 0.0), (4.0, -1.314736)),
    ],
)
def test_set_connection_power_signs(direction, load, sgen):
    """Underexcited: load q is positive, sgen q is negative."""
    net = build_net()
    connection = add_connection(net, bus=1)
    set_connection_power(net, connection, direction, p_mw=4.0, cos_phi=0.95)
    for table, index, expected in [
        (net.load, connection.load_index, load),
        (net.sgen, connection.sgen_index, sgen),
    ]:
        actual = (table.p_mw.at[index], table.q_mvar.at[index])
        assert actual == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("direction", "p_mw", "cos_phi"),
    [("sideways", 1.0, 1.0), ("import", -1.0, 1.0), ("import", 1.0, 0.0)],
)
def test_set_connection_power_rejects_invalid_input(direction, p_mw, cos_phi):
    net = build_net()
    connection = add_connection(net, bus=1)
    with pytest.raises(ValueError):
        set_connection_power(net, connection, direction, p_mw, cos_phi)


@pytest.mark.parametrize(
    ("direction", "limits", "exact_p_mw", "kind"),
    [
        ("import", {}, 5.507, "undervoltage"),
        ("export", {}, 4.258, "overvoltage"),
        ("import", {"max_loading_percent": 40.0}, 4.067, "overload"),
    ],
)
def test_clean_base_case_matches_hand_calculation(direction, limits, exact_p_mw, kind):
    result = search(build_net(), direction, with_values("limits", **limits))
    assert result.baseline_status == "clean"
    assert result.search_status == "physical_limit"
    assert exact_p_mw - 0.051 <= result.p_last_allowed_mw <= exact_p_mw + 0.001
    assert result.p_first_rejected_mw >= exact_p_mw - 0.001
    assert result.p_first_rejected_mw - result.p_last_allowed_mw <= 0.05
    assert result.rejection.kind == kind
    assert result.absolute_capacity_mw == result.p_last_allowed_mw
    assert result.relative_capacity_mw == result.p_last_allowed_mw
    assert result.n_failed_probes == 0
    assert result.n_probes > 1


@pytest.mark.parametrize("direction", ["import", "export"])
def test_both_interval_ends_can_be_reproduced(direction):
    net = build_net()
    connection = add_connection(net, bus=1)
    baseline = solve_state(net)
    result = find_capacity(net, connection, direction, baseline, CONFIG)
    for p_mw, allowed in [
        (result.p_last_allowed_mw, True),
        (result.p_first_rejected_mw, False),
    ]:
        set_connection_power(net, connection, direction, p_mw, cos_phi=1.0)
        check = check_against_baseline(net, baseline, CONFIG["limits"])
        assert check.allowed is allowed


def test_changing_the_direction_resets_the_other_element():
    net = build_net()
    connection = add_connection(net, bus=1)
    set_connection_power(net, connection, "import", 3.0, cos_phi=0.95)
    set_connection_power(net, connection, "export", 2.0, cos_phi=1.0)
    assert net.load.p_mw.at[connection.load_index] == 0.0
    assert net.load.q_mvar.at[connection.load_index] == 0.0
    assert net.sgen.p_mw.at[connection.sgen_index] == 2.0


def test_violated_base_case_has_no_absolute_band():
    """Import relieves the overvoltage, export makes it worse."""
    config = with_values("limits", u_min_pu=0.95)
    export = search(build_net(sgen_p_mw=5.0), "export", config)
    imported = search(build_net(sgen_p_mw=5.0), "import", config)
    for result in (export, imported):
        assert result.baseline_status == "violated"
        assert result.absolute_capacity_mw is None
        assert result.search_status == "physical_limit"
    assert export.relative_capacity_mw <= 0.05
    assert export.rejection.kind == "overvoltage"
    assert imported.relative_capacity_mw == pytest.approx(13.70, abs=0.06)
    assert imported.rejection.kind == "undervoltage"


def test_search_limit_is_marked():
    result = search(build_net(), "import", with_values("capacity", p_max_mw=1.0))
    assert result.search_status == "search_limit"
    assert result.p_last_allowed_mw == 1.0
    assert result.p_first_rejected_mw is None
    assert result.rejection is None
    assert result.n_probes == 1


def test_failed_base_case_gives_no_capacity():
    result = search(build_net(load_p_mw=500.0), "export")
    assert result.baseline_status == "failed"
    assert result.search_status == "no_baseline"
    assert result.absolute_capacity_mw is None
    assert result.relative_capacity_mw is None
    assert result.p_last_allowed_mw is None
    assert result.p_first_rejected_mw is None
    assert result.n_probes == 0


def test_not_converged_upper_probe_does_not_hide_the_physical_limit():
    result = search(build_net(), "import", with_values("capacity", p_max_mw=500.0))
    assert result.search_status == "physical_limit"
    assert result.rejection.kind == "undervoltage"
    assert result.p_last_allowed_mw == pytest.approx(5.507, abs=0.06)
    assert result.n_failed_probes >= 1


@pytest.mark.parametrize("failure_kind", ["not_converged", "no_result"])
def test_numerical_upper_bound_is_not_a_physical_limit(monkeypatch, failure_kind):
    net = build_net()

    def fake_check(net, baseline, limits):
        if net.load.p_mw.sum() <= 3.0:
            return LimitCheck(True, None, None, "ok", None)
        return LimitCheck(False, None, None, failure_kind, None)

    monkeypatch.setattr(capacity, "check_against_baseline", fake_check)
    result = search(net, "import")
    assert result.search_status == "numerical_limit"
    assert 2.95 <= result.p_last_allowed_mw <= 3.0
    assert result.p_first_rejected_mw > 3.0
    assert result.rejection.kind == failure_kind
    assert result.n_failed_probes >= 1


@pytest.mark.parametrize(
    ("load", "sgen", "status", "kind"),
    [
        (0.0, 0.0, "clean", None),
        (0.0, 5.0, "violated", "overvoltage"),
        (500.0, 0.0, "failed", "not_converged"),
    ],
)
def test_classify_baseline(load, sgen, status, kind):
    state = solve_state(build_net(load_p_mw=load, sgen_p_mw=sgen))
    baseline = classify_baseline(state, CONFIG["limits"])
    assert baseline.status == status
    assert baseline.kind == kind


@pytest.mark.parametrize(
    ("kind", "element_type", "value", "base", "expected"),
    [
        ("overvoltage", "bus", 1.03, 1.01, (1.02, None, "u_pu")),
        ("overvoltage", "bus", 1.04, 1.03, (1.02, 1e-4, "u_pu")),
        ("undervoltage", "bus", 0.96, 0.99, (0.97, None, "u_pu")),
        ("undervoltage", "bus", 0.95, 0.96, (0.97, 1e-4, "u_pu")),
        ("overload", "line", 120.0, 80.0, (100.0, None, "loading_percent")),
        ("overload", "line", 120.0, 110.0, (100.0, 0.1, "loading_percent")),
    ],
)
def test_describe_limit(kind, element_type, value, base, expected):
    if element_type == "bus":
        state = NetState({1: base}, {})
    else:
        state = NetState({}, {(element_type, 1): base})
    rejection = LimitCheck(False, element_type, 1, kind, value)
    detail = describe_limit(rejection, state, CONFIG["limits"])
    threshold, tolerance, unit = expected
    assert detail.value == value
    assert detail.base_value == base
    assert detail.threshold == threshold
    assert detail.tolerance == tolerance
    assert detail.unit == unit


@pytest.mark.parametrize("values", [{"p_max_mw": 0.0}, {"tolerance_p_mw": 0.0}])
def test_invalid_search_settings_raise(values):
    with pytest.raises(ValueError):
        search(build_net(), "import", with_values("capacity", **values))


def test_run_capacity_returns_one_row_per_step_and_direction():
    profiles = {("load", "p_mw"): pd.DataFrame({0: [0.0, 2.0]}, index=[5, 6])}
    table = run_capacity(build_net(), profiles, bus=1, config=CONFIG)
    assert list(table.step) == [5, 5, 6, 6]
    assert list(table.direction) == ["import", "export"] * 2
    assert list(table.baseline_status) == ["clean"] * 4
    assert table.baseline_kind.isna().all()
    imports = table[table.direction == "import"].absolute_capacity_mw.to_list()
    # 2 MW existing load at the same bus reduce the free import capacity
    assert imports == pytest.approx([5.507, 3.507], abs=0.06)


def test_run_capacity_separates_violated_and_failed_base_cases():
    profiles = {
        ("load", "p_mw"): pd.DataFrame({0: [0.0, 500.0]}),
        ("sgen", "p_mw"): pd.DataFrame({0: [5.0, 0.0]}),
    }
    table = run_capacity(build_net(), profiles, bus=1, config=CONFIG)
    violated = table[table.step == 0]
    failed = table[table.step == 1]

    assert list(violated.baseline_status) == ["violated"] * 2
    assert violated.absolute_capacity_mw.isna().all()
    assert violated.relative_capacity_mw.notna().all()
    assert list(violated.baseline_unit) == ["u_pu"] * 2
    export = violated[violated.direction == "export"].iloc[0]
    assert export.limit_base_value == pytest.approx(1.023238, abs=1e-5)
    assert export.limit_threshold == 1.02
    assert export.limit_tolerance == 1e-4
    assert export.limit_value > export.limit_base_value + export.limit_tolerance

    assert list(failed.baseline_status) == ["failed"] * 2
    assert list(failed.search_status) == ["no_baseline"] * 2
    assert failed.absolute_capacity_mw.isna().all()
    assert failed.relative_capacity_mw.isna().all()


def test_run_capacity_uses_the_given_base_cases():
    profiles = {("load", "p_mw"): pd.DataFrame({0: [0.0, 2.0]}, index=[5, 6])}
    requested = []

    def get_baseline(step):
        requested.append(step)
        net = build_net()
        apply_time_step(net, profiles, step)
        return solve_state(net)

    cached = run_capacity(build_net(), profiles, 1, CONFIG, get_baseline)
    direct = run_capacity(build_net(), profiles, 1, CONFIG)
    assert requested == [5, 6]
    pd.testing.assert_frame_equal(cached, direct)


def test_run_capacity_does_not_replace_a_failed_base_case():
    profiles = {("load", "p_mw"): pd.DataFrame({0: [0.0]})}
    failed = solve_state(build_net(load_p_mw=500.0))
    table = run_capacity(build_net(), profiles, 1, CONFIG, lambda step: failed)
    assert list(table.search_status) == ["no_baseline"] * 2


def test_run_capacity_keeps_the_legacy_columns():
    """The current scripts still read these columns."""
    profiles = {("load", "p_mw"): pd.DataFrame({0: [0.0, 500.0]})}
    config = with_values("capacity", p_max_mw=5.0)
    table = run_capacity(build_net(), profiles, bus=1, config=config)
    assert table.capacity_mw.equals(table.relative_capacity_mw)
    assert not table.base_violation.any()
    assert list(table.limit_kind) == [
        "search_limit",  # step 0 import: 5 MW stay below the 5.5 MW limit
        "overvoltage",
        "no_baseline",
        "no_baseline",
    ]


def test_counter_check_on_the_simbench_grid():
    config = load_config(CONFIG_PATH)
    net, profiles = load_network(config["grid_code"])
    apply_time_step(net, profiles, config["window"]["start_step"])
    connection = add_connection(net, bus=config["capacity"]["connection_buses"][0])
    baseline = solve_state(net)
    cos_phi = config["capacity"]["cos_phi"]
    for direction in ["import", "export"]:
        result = find_capacity(net, connection, direction, baseline, config)
        checks = [(result.p_last_allowed_mw, True)]
        if result.search_status == "physical_limit":
            checks.append((result.p_first_rejected_mw, False))
        for p_mw, allowed in checks:
            set_connection_power(net, connection, direction, p_mw, cos_phi)
            check = check_against_baseline(net, baseline, config["limits"])
            assert check.allowed is allowed
        set_connection_power(net, connection, direction, 0.0, cos_phi)
