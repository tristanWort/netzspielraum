"""Tests for complete capacity runs over several connection buses."""

import json

import pandapower as pp
import pandas as pd
import pytest

from netzspielraum.capacity import run_capacity
from netzspielraum.grid import slice_profiles
from netzspielraum.runner import (
    FLAGGED_FILE,
    RESULT_FORMAT_VERSION,
    SUMMARY_FILE,
    execute_run,
    find_latest_run,
)
from netzspielraum.scenarios import Scenario, materialize_scenario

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
        "connection_buses": [0, 1],
        "cos_phi": 1.0,
        "p_max_mw": 20.0,
        "tolerance_p_mw": 0.05,
    },
}
LOWER_VOLTAGE = Scenario("B", 0.99, 1.0, 0.001)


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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_summary(run_dir):
    return read_json(run_dir / SUMMARY_FILE)


def test_run_matches_the_calculation_without_cache(tmp_path):
    run_dir = execute_run(CONFIG, load_inputs, tmp_path, tmp_path)
    for bus in (0, 1):
        table = pd.read_parquet(run_dir / f"capacity_bus_{bus}.parquet")
        net, profiles, _ = load_inputs()
        window = slice_profiles(profiles, **CONFIG["window"])
        expected = run_capacity(net, window, bus, CONFIG)
        pd.testing.assert_frame_equal(table[expected.columns], expected)


def test_run_identifies_its_rows(tmp_path):
    run_dir = execute_run(CONFIG, load_inputs, tmp_path, tmp_path)
    manifest = read_json(run_dir / "manifest.json")
    table = pd.read_parquet(run_dir / "capacity_bus_1.parquet")
    assert run_dir.name == manifest["run_id"]
    assert set(table.run_id) == {manifest["run_id"]}
    assert list(table.timestamp[::2]) == ["00:15", "00:30", "00:45"]


def test_run_solves_each_base_case_once(tmp_path):
    summary = read_summary(execute_run(CONFIG, load_inputs, tmp_path, tmp_path))
    assert summary["result_format_version"] == RESULT_FORMAT_VERSION
    assert summary["n_baseline_power_flows"] == 3  # not 6 for two buses
    assert [entry["bus"] for entry in summary["buses"]] == [0, 1]
    for entry in summary["buses"]:
        assert entry["rows"] == 6
        assert entry["n_search_power_flows"] > 0
        assert entry["runtime_s"] >= 0


def test_scenario_run_uses_the_materialized_inputs(tmp_path):
    run_dir = execute_run(CONFIG, load_inputs, tmp_path, tmp_path, LOWER_VOLTAGE)
    table = pd.read_parquet(run_dir / "capacity_bus_1.parquet")

    net, profiles, _ = load_inputs()
    effective = materialize_scenario(net, profiles, LOWER_VOLTAGE)
    window = slice_profiles(effective.profiles, **CONFIG["window"])
    expected = run_capacity(effective.net, window, 1, CONFIG)
    pd.testing.assert_frame_equal(table[expected.columns], expected)
    # the overvoltage of step 2 disappears with the lower external voltage
    assert set(table[table.step == 2].baseline_status) == {"clean"}


def test_scenario_is_recorded_in_manifest_and_summary(tmp_path):
    run_dir = execute_run(CONFIG, load_inputs, tmp_path, tmp_path, LOWER_VOLTAGE)
    manifest = read_json(run_dir / "manifest.json")
    assert manifest["inputs"]["config"]["scenario"] == {
        "scenario_id": LOWER_VOLTAGE.scenario_id,
        "name": "B",
        "fingerprint": LOWER_VOLTAGE.fingerprint,
        "assumptions": LOWER_VOLTAGE.assumptions,
        "sgen_indices": [0],
    }
    summary = read_summary(run_dir)
    assert summary["scenario_id"] == LOWER_VOLTAGE.scenario_id
    assert summary["n_flagged_sgen_values"] == 0
    assert "scenario" not in CONFIG


def test_run_without_scenario_records_none(tmp_path):
    run_dir = execute_run(CONFIG, load_inputs, tmp_path, tmp_path)
    manifest = read_json(run_dir / "manifest.json")
    assert "scenario" not in manifest["inputs"]["config"]
    assert read_summary(run_dir)["scenario_id"] is None
    assert not (run_dir / FLAGGED_FILE).exists()


def test_scenario_label_does_not_change_the_baseline_id(tmp_path):
    renamed = Scenario("other", 0.99, 1.0, 0.001)
    manifests = [
        read_json(
            execute_run(CONFIG, load_inputs, tmp_path, tmp_path, scenario)
            / "manifest.json"
        )
        for scenario in (LOWER_VOLTAGE, renamed)
    ]
    assert manifests[0]["baseline_id"] == manifests[1]["baseline_id"]


def test_flagged_negative_feed_in_is_stored(tmp_path):
    def noisy_load():
        net, profiles, time_axis = load_inputs()
        profiles[("sgen", "p_mw")] = pd.DataFrame({0: [0.0, -0.5, 5.0, 0.0]})
        return net, profiles, time_axis

    run_dir = execute_run(CONFIG, noisy_load, tmp_path, tmp_path, LOWER_VOLTAGE)
    flagged = pd.read_csv(run_dir / FLAGGED_FILE)
    assert flagged.to_dict("records") == [{"step": 1, "sgen": 0, "p_mw": -0.5}]
    assert read_summary(run_dir)["n_flagged_sgen_values"] == 1


def test_config_with_a_scenario_entry_raises(tmp_path):
    config = CONFIG | {"scenario": {}}
    with pytest.raises(ValueError):
        execute_run(config, load_inputs, tmp_path, tmp_path)
    assert not list(tmp_path.iterdir())


def test_runs_do_not_overwrite_each_other(tmp_path):
    first = execute_run(CONFIG, load_inputs, tmp_path, tmp_path)
    second = execute_run(CONFIG, load_inputs, tmp_path, tmp_path)
    assert first != second
    assert (first / SUMMARY_FILE).exists()
    assert (second / SUMMARY_FILE).exists()


def test_interrupted_run_is_not_reported_as_latest(tmp_path):
    calls = []

    def failing_load():
        calls.append(1)
        if len(calls) == 3:  # second connection bus
            raise RuntimeError("interrupted")
        return load_inputs()

    with pytest.raises(RuntimeError):
        execute_run(CONFIG, failing_load, tmp_path, tmp_path)
    assert list(tmp_path.glob("*/capacity_bus_0.parquet"))
    with pytest.raises(FileNotFoundError):
        find_latest_run(tmp_path)


def test_changed_net_between_loads_raises(tmp_path):
    calls = []

    def changing_load():
        calls.append(1)
        net, profiles, time_axis = load_inputs()
        if len(calls) > 1:
            net = build_net(slack_u_pu=1.01)
        return net, profiles, time_axis

    with pytest.raises(ValueError):
        execute_run(CONFIG, changing_load, tmp_path, tmp_path)


def test_duplicate_connection_buses_raise(tmp_path):
    config = CONFIG | {
        "capacity": CONFIG["capacity"] | {"connection_buses": [1, 1]}
    }
    with pytest.raises(ValueError):
        execute_run(config, load_inputs, tmp_path, tmp_path)
    assert not list(tmp_path.iterdir())


def test_find_latest_run_picks_the_newest_complete_run(tmp_path):
    for name, complete in [
        ("20300101T000000Z-a", True),
        ("20300102T000000Z-b", True),
        ("20300103T000000Z-c", False),
    ]:
        (tmp_path / name).mkdir()
        if complete:
            (tmp_path / name / SUMMARY_FILE).write_text("{}", encoding="utf-8")
    assert find_latest_run(tmp_path).name == "20300102T000000Z-b"
