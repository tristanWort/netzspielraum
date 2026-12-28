"""Tests for the shared in-memory base case cache."""

from pathlib import Path

import pandapower as pp
import pandas as pd
import pytest

from netzspielraum.baseline import BaselineCache, freeze_state
from netzspielraum.capacity import DIRECTIONS, add_connection, find_capacity
from netzspielraum.grid import apply_time_step, load_config, load_network
from netzspielraum.manifest import compute_baseline_identity
from netzspielraum.solver import NetState, check_state, solve_state

CONFIG_PATH = Path(__file__).parents[1] / "config" / "demo.yaml"

# Test tolerances for comparing two power flows, not grid limits
SAME_U_PU = 1e-9
SAME_LOADING_PERCENT = 1e-6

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


def build_profiles():
    """Step 0: clean, step 1: overvoltage, step 2: not converged."""
    return {
        ("load", "p_mw"): pd.DataFrame({0: [2.0, 0.0, 500.0]}),
        ("sgen", "p_mw"): pd.DataFrame({0: [0.0, 5.0, 0.0]}),
    }


def build_time_axis():
    return pd.Series(["00:00", "00:15", "00:30"])


def build_cache(net=None, profiles=None):
    return BaselineCache(
        build_net() if net is None else net,
        build_profiles() if profiles is None else profiles,
        build_time_axis(),
    )


def direct_state(step):
    net = build_net()
    apply_time_step(net, build_profiles(), step)
    return solve_state(net)


def test_freeze_state_protects_and_detaches_the_snapshot():
    u_pu, loading = {0: 1.0}, {("line", 0): 50.0}
    frozen = freeze_state(NetState(u_pu, loading))
    u_pu[0], loading[("line", 0)] = 9.0, 9.0
    assert frozen == NetState({0: 1.0}, {("line", 0): 50.0})
    with pytest.raises(TypeError):
        frozen.u_pu[0] = 1.1
    with pytest.raises(TypeError):
        frozen.loading_percent[("line", 0)] = 1.0


def test_frozen_state_keeps_the_nominal_voltages():
    frozen = freeze_state(NetState({0: 1.0}, {}, vn_kv={0: 20.0}))
    assert frozen.vn_kv == {0: 20.0}
    with pytest.raises(TypeError):
        frozen.vn_kv[0] = 110.0


def test_cached_state_supports_the_voltage_selection():
    cache = build_cache()
    state = cache.get(1, cache.baseline_id)
    limits = CONFIG["limits"] | {"u_check_vn_kv": [20.0]}
    assert check_state(state, limits) == check_state(state, CONFIG["limits"])


def test_cache_uses_the_baseline_identity_of_its_inputs():
    expected = compute_baseline_identity(
        build_net(), build_profiles(), build_time_axis()
    )
    cache = build_cache()
    assert cache.baseline_id == expected.baseline_id
    assert cache.n_solved == 0


@pytest.mark.parametrize("step", [0, 1, 2])
def test_cached_state_equals_the_direct_solution(step):
    cache = build_cache()
    assert cache.get(step, cache.baseline_id) == direct_state(step)


def test_each_step_is_solved_once():
    cache = build_cache()
    first = cache.get(0, cache.baseline_id)
    assert cache.get(0, cache.baseline_id) is first
    assert cache.n_solved == 1
    cache.get(1, cache.baseline_id)
    assert cache.n_solved == 2


def test_order_of_requests_does_not_matter():
    forward, backward = build_cache(), build_cache()
    states = [forward.get(step, forward.baseline_id) for step in (0, 1)]
    reverse = [backward.get(step, backward.baseline_id) for step in (1, 0)]
    assert states == reverse[::-1]


def test_failed_base_case_is_reused_and_never_allowed():
    cache = build_cache()
    state = cache.get(2, cache.baseline_id)
    assert state.failure.kind == "not_converged"
    assert cache.get(2, cache.baseline_id) is state
    assert cache.n_solved == 1
    assert not check_state(state, CONFIG["limits"]).allowed

    net = build_net()
    connection = add_connection(net, bus=1)
    result = find_capacity(net, connection, "import", state, CONFIG)
    assert result.search_status == "no_baseline"
    assert result.absolute_capacity_mw is None


def test_new_limits_are_applied_to_the_cached_state():
    cache = build_cache()
    state = cache.get(1, cache.baseline_id)
    assert not check_state(state, CONFIG["limits"]).allowed
    assert check_state(state, CONFIG["limits"] | {"u_max_pu": 1.05}).allowed
    assert cache.n_solved == 1


@pytest.mark.parametrize("changed", ["slack", "profiles"])
def test_changed_physics_do_not_match_the_cache(changed):
    cache = build_cache()
    cache.get(0, cache.baseline_id)
    net, profiles = build_net(), build_profiles()
    if changed == "slack":
        net = build_net(slack_u_pu=1.01)
    else:
        profiles[("load", "p_mw")].loc[0, 0] = 2.1
    other = compute_baseline_identity(net, profiles, build_time_axis())
    with pytest.raises(ValueError):
        cache.get(0, other.baseline_id)


def test_later_changes_of_the_inputs_do_not_reach_the_cache():
    net, profiles = build_net(), build_profiles()
    cache = build_cache(net, profiles)
    net.ext_grid.loc[0, "vm_pu"] = 1.01
    profiles[("load", "p_mw")].loc[0, 0] = 4.0
    add_connection(net, bus=1)
    assert cache.get(0, cache.baseline_id) == direct_state(0)


def test_cache_does_not_modify_the_given_net():
    net = build_net()
    cache = build_cache(net)
    cache.get(1, cache.baseline_id)
    assert net.sgen.p_mw.at[0] == 0.0


def test_unknown_step_raises():
    cache = build_cache()
    with pytest.raises(KeyError):
        cache.get(3, cache.baseline_id)
    assert cache.n_solved == 0


@pytest.mark.parametrize("step", [0, 1, 2])
def test_search_gives_the_same_result_with_and_without_cache(step):
    cache = build_cache()
    cached = cache.get(step, cache.baseline_id)
    for direction in DIRECTIONS:
        results = []
        for state in (cached, direct_state(step)):
            net = build_net()
            apply_time_step(net, build_profiles(), step)
            connection = add_connection(net, bus=1)
            results.append(find_capacity(net, connection, direction, state, CONFIG))
        assert results[0] == results[1]


@pytest.fixture(scope="module")
def simbench_case():
    config = load_config(CONFIG_PATH)
    net, profiles = load_network(config["grid_code"])
    cache = BaselineCache(net, profiles, net.profiles["load"]["time"])
    step = config["window"]["start_step"]
    return config, profiles, cache, cache.get(step, cache.baseline_id), step


def test_simbench_zero_power_connection_keeps_the_base_case(simbench_case):
    config, profiles, _, cached, step = simbench_case
    for bus in config["capacity"]["connection_buses"]:
        net, _ = load_network(config["grid_code"])
        apply_time_step(net, profiles, step)
        add_connection(net, bus)
        state = solve_state(net)
        assert state.failure is None
        assert dict(cached.u_pu) == pytest.approx(state.u_pu, abs=SAME_U_PU)
        assert dict(cached.loading_percent) == pytest.approx(
            state.loading_percent, abs=SAME_LOADING_PERCENT
        )


def test_simbench_search_is_unchanged_with_cache(simbench_case):
    config, profiles, _, cached, step = simbench_case
    for bus in config["capacity"]["connection_buses"]:
        net, _ = load_network(config["grid_code"])
        apply_time_step(net, profiles, step)
        connection = add_connection(net, bus)
        direct = solve_state(net)
        for direction in DIRECTIONS:
            with_cache, without = (
                find_capacity(net, connection, direction, state, config)
                for state in (cached, direct)
            )
            assert with_cache.search_status == without.search_status
            assert with_cache.p_last_allowed_mw == without.p_last_allowed_mw
            assert with_cache.p_first_rejected_mw == without.p_first_rejected_mw
            if without.rejection is not None:
                assert with_cache.rejection.kind == without.rejection.kind
                assert (
                    with_cache.rejection.element_index
                    == without.rejection.element_index
                )
