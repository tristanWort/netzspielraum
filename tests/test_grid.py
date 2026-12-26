"""Tests for loading the grid, the config and the time series."""

from pathlib import Path

import pandapower as pp
import pandas as pd
import pytest

from netzspielraum.grid import (
    apply_time_step,
    load_config,
    load_network,
    slice_profiles,
)

CONFIG_PATH = Path(__file__).parents[1] / "config" / "demo.yaml"
STEPS_PER_YEAR = 366 * 96  # SimBench time series are based on 2016 (leap year)
SGEN_NOISE_P_MW = 1e-4  # test tolerance (100 W), not a grid limit


def build_net():
    net = pp.create_empty_network()
    bus = pp.create_bus(net, vn_kv=20.0)
    pp.create_load(net, bus, p_mw=0.0, q_mvar=0.0)
    pp.create_sgen(net, bus, p_mw=0.0, q_mvar=0.0)
    return net


def build_profiles():
    """Three time steps for one load and one sgen, both with positive values."""
    return {
        ("load", "p_mw"): pd.DataFrame({0: [1.0, 2.0, 3.0]}),
        ("load", "q_mvar"): pd.DataFrame({0: [0.1, 0.2, 0.3]}),
        ("sgen", "p_mw"): pd.DataFrame({0: [4.0, 5.0, 6.0]}),
    }


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def simbench_data(config):
    return load_network(config["grid_code"])


def test_load_config_reads_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("grid_code: abc\nlimits:\n  u_min_pu: 0.95\n", encoding="utf-8")
    assert load_config(path) == {"grid_code": "abc", "limits": {"u_min_pu": 0.95}}


def test_slice_profiles_keeps_absolute_step_labels():
    window = slice_profiles(build_profiles(), start_step=1, n_steps=2)
    frame = window[("load", "p_mw")]
    assert list(frame.index) == [1, 2]
    assert list(frame[0]) == [2.0, 3.0]


def test_slice_profiles_drops_profiles_without_elements():
    profiles = build_profiles() | {("gen", "p_mw"): pd.DataFrame()}
    window = slice_profiles(profiles, start_step=0, n_steps=1)
    assert ("gen", "p_mw") not in window


@pytest.mark.parametrize(("start_step", "n_steps"), [(-1, 1), (0, 0), (2, 2)])
def test_slice_profiles_rejects_invalid_window(start_step, n_steps):
    with pytest.raises(ValueError):
        slice_profiles(build_profiles(), start_step, n_steps)


def test_apply_time_step_writes_load_and_sgen():
    net = build_net()
    apply_time_step(net, build_profiles(), step=1)
    assert net.load.p_mw.at[0] == 2.0
    assert net.load.q_mvar.at[0] == 0.2
    assert net.sgen.p_mw.at[0] == 5.0


def test_apply_time_step_rejects_missing_values():
    profiles = build_profiles()
    profiles[("load", "p_mw")].loc[1, 0] = float("nan")
    with pytest.raises(ValueError):
        apply_time_step(build_net(), profiles, step=1)


def test_apply_time_step_rejects_unknown_element():
    profiles = {("load", "p_mw"): pd.DataFrame({7: [1.0]})}
    with pytest.raises(KeyError):
        apply_time_step(build_net(), profiles, step=0)


def test_load_network_provides_a_full_year(simbench_data):
    _, profiles = simbench_data
    for key in [("load", "p_mw"), ("load", "q_mvar"), ("sgen", "p_mw")]:
        assert len(profiles[key]) == STEPS_PER_YEAR


def test_every_load_and_sgen_has_a_profile(simbench_data):
    net, profiles = simbench_data
    assert set(profiles[("load", "p_mw")].columns) == set(net.load.index)
    assert set(profiles[("sgen", "p_mw")].columns) == set(net.sgen.index)


def test_scaling_is_neutral(simbench_data):
    """pandapower multiplies p_mw by scaling, so it must not distort the profiles."""
    net, _ = simbench_data
    assert (net.load.scaling == 1.0).all()
    assert (net.sgen.scaling == 1.0).all()


def test_load_is_never_negative(simbench_data):
    """Pins the sign convention of the load profiles over the full year."""
    _, profiles = simbench_data
    assert profiles[("load", "p_mw")].min().min() >= 0


def test_sgen_is_feed_in_apart_from_noise(simbench_data):
    """Pins the sign convention of the sgen profiles over the full year.

    Some wind profiles (WP4) dip slightly below zero, about -13 W in the
    first winter week. The data stays unchanged.
    """
    _, profiles = simbench_data
    assert profiles[("sgen", "p_mw")].min().min() >= -SGEN_NOISE_P_MW
