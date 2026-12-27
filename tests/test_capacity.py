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

from netzspielraum.capacity import (
    add_connection,
    find_capacity,
    run_capacity,
    set_connection_power,
)
from netzspielraum.grid import apply_time_step, load_config, load_network
from netzspielraum.solver import check_against_baseline, solve_state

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
def test_capacity_matches_hand_calculation(direction, limits, exact_p_mw, kind):
    result = search(build_net(), direction, with_values("limits", **limits))
    assert exact_p_mw - 0.051 <= result.p_mw <= exact_p_mw + 0.001
    assert result.kind == kind


@pytest.mark.parametrize("direction", ["import", "export"])
def test_counter_check_below_and_above_the_capacity(direction):
    net = build_net()
    connection = add_connection(net, bus=1)
    baseline = solve_state(net)
    result = find_capacity(net, connection, direction, baseline, CONFIG)
    for p_mw, allowed in [(result.p_mw, True), (result.p_mw + 0.05, False)]:
        set_connection_power(net, connection, direction, p_mw, cos_phi=1.0)
        check = check_against_baseline(net, baseline, CONFIG["limits"])
        assert check.allowed is allowed


def test_violated_base_case_blocks_only_the_worsening_direction():
    config = with_values("limits", u_min_pu=0.95)
    export = search(build_net(sgen_p_mw=5.0), "export", config)
    assert export.p_mw <= 0.05
    assert export.kind == "overvoltage"
    imported = search(build_net(sgen_p_mw=5.0), "import", config)
    assert imported.p_mw == pytest.approx(13.70, abs=0.06)
    assert imported.kind == "undervoltage"


def test_search_limit_is_marked():
    result = search(build_net(), "import", with_values("capacity", p_max_mw=1.0))
    assert result.p_mw == 1.0
    assert result.kind == "search_limit"


def test_failed_base_case_gives_zero():
    result = search(build_net(load_p_mw=500.0), "export")
    assert result.p_mw == 0.0
    assert result.kind == "no_baseline"


@pytest.mark.parametrize("values", [{"p_max_mw": 0.0}, {"tolerance_p_mw": 0.0}])
def test_invalid_search_settings_raise(values):
    with pytest.raises(ValueError):
        search(build_net(), "import", with_values("capacity", **values))


def test_run_capacity_returns_one_row_per_step_and_direction():
    profiles = {("load", "p_mw"): pd.DataFrame({0: [0.0, 2.0]}, index=[5, 6])}
    table = run_capacity(build_net(), profiles, bus=1, config=CONFIG)
    assert list(table.step) == [5, 5, 6, 6]
    assert list(table.direction) == ["import", "export"] * 2
    assert not table.base_violation.any()
    imports = table[table.direction == "import"].capacity_mw.to_list()
    # 2 MW existing load at the same bus reduce the free import capacity
    assert imports == pytest.approx([5.507, 3.507], abs=0.06)


def test_counter_check_on_the_simbench_grid():
    config = load_config(CONFIG_PATH)
    net, profiles = load_network(config["grid_code"])
    apply_time_step(net, profiles, config["window"]["start_step"])
    connection = add_connection(net, bus=config["capacity"]["connection_buses"][0])
    baseline = solve_state(net)
    step_mw = config["capacity"]["tolerance_p_mw"]
    cos_phi = config["capacity"]["cos_phi"]
    for direction in ["import", "export"]:
        result = find_capacity(net, connection, direction, baseline, config)
        checks = [(result.p_mw, True)]
        if result.kind != "search_limit":
            checks.append((result.p_mw + step_mw, False))
        for p_mw, allowed in checks:
            set_connection_power(net, connection, direction, p_mw, cos_phi)
            check = check_against_baseline(net, baseline, config["limits"])
            assert check.allowed is allowed
        set_connection_power(net, connection, direction, 0.0, cos_phi)
