"""Tests for the identity of base cases and capacity runs."""

import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import pandapower as pp
import pandas as pd
import pytest

from netzspielraum.grid import apply_time_step, load_config, load_network
from netzspielraum.manifest import (
    build_manifest,
    canonical_json,
    compute_baseline_identity,
    git_state,
    hash_network,
    hash_profiles,
    hash_sources,
    software_versions,
    write_manifest,
)

CONFIG_PATH = Path(__file__).parents[1] / "config" / "demo.yaml"
NOW = datetime(2030, 1, 2, 3, 4, 5, tzinfo=UTC)

# Test values only, not grid planning criteria
CONFIG = {
    "grid_code": "test",
    "window": {"start_step": 0, "n_steps": 2},
    "limits": {"u_min_pu": 0.95, "u_max_pu": 1.05},
    "capacity": {"connection_buses": [1], "p_max_mw": 20.0},
}


def build_net():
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
    pp.create_load(net, bus_2, p_mw=1.0, q_mvar=0.0)
    pp.create_sgen(net, bus_2, p_mw=0.0, q_mvar=0.0)
    return net


def build_profiles():
    return {("load", "p_mw"): pd.DataFrame({0: [1.0, 2.0]})}


def build_time_axis():
    return pd.Series(["01.01.2016 00:00", "01.01.2016 00:15"])


def identity(net=None, profiles=None, time_axis=None):
    return compute_baseline_identity(
        build_net() if net is None else net,
        build_profiles() if profiles is None else profiles,
        build_time_axis() if time_axis is None else time_axis,
    )


def test_canonical_json_ignores_key_order():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_canonical_json_rejects_non_finite_values(bad):
    with pytest.raises(ValueError):
        canonical_json({"value": bad})


def test_baseline_id_is_reproducible():
    assert identity().baseline_id == identity().baseline_id


def test_network_hash_ignores_the_applied_time_step():
    net = build_net()
    before = hash_network(net, build_profiles())
    apply_time_step(net, build_profiles(), step=1)
    pp.runpp(net)
    assert hash_network(net, build_profiles()) == before


def test_network_hash_does_not_modify_the_net():
    net = build_net()
    hash_network(net, build_profiles())
    assert net.load.p_mw.at[0] == 1.0


def test_network_hash_rejects_unknown_profile_elements():
    profiles = {("load", "p_mw"): pd.DataFrame({7: [1.0, 2.0]})}
    with pytest.raises(KeyError):
        hash_network(build_net(), profiles)


@pytest.mark.parametrize(
    ("table", "column", "value"),
    [
        ("ext_grid", "vm_pu", 1.015),
        ("line", "in_service", False),
        ("sgen", "p_mw", 0.5),  # not driven by a profile
        ("load", "q_mvar", 0.5),  # not driven by a profile
    ],
)
def test_physical_change_changes_the_baseline_id(table, column, value):
    net = build_net()
    net[table].loc[0, column] = value
    assert identity(net=net).baseline_id != identity().baseline_id


def test_changed_profile_value_changes_the_baseline_id():
    profiles = {("load", "p_mw"): pd.DataFrame({0: [1.0, 2.001]})}
    assert identity(profiles=profiles).baseline_id != identity().baseline_id


def test_changed_time_axis_changes_the_baseline_id():
    time_axis = pd.Series(["01.01.2017 00:00", "01.01.2017 00:15"])
    assert identity(time_axis=time_axis).baseline_id != identity().baseline_id


@pytest.mark.parametrize(
    ("values", "time_axis"),
    [
        ([1.0, float("nan")], ["a", "b"]),
        ([1.0, float("inf")], ["a", "b"]),
        ([1.0, 2.0], ["a"]),
        ([1.0, 2.0], ["a", None]),
    ],
)
def test_hash_profiles_rejects_bad_data(values, time_axis):
    profiles = {("load", "p_mw"): pd.DataFrame({0: values})}
    with pytest.raises(ValueError):
        hash_profiles(profiles, pd.Series(time_axis))


def test_hash_profiles_accepts_repeated_local_time_stamps():
    """Local time repeats one hour when daylight saving time ends."""
    repeated = pd.Series(["30.10.2016 02:00", "30.10.2016 02:00"])
    assert hash_profiles(build_profiles(), repeated)


@pytest.mark.parametrize(
    ("profile_index", "time_index"), [([1, 0], [0, 1]), ([0, 0], [0, 0])]
)
def test_hash_profiles_rejects_ambiguous_steps(profile_index, time_index):
    profiles = {("load", "p_mw"): pd.DataFrame({0: [1.0, 2.0]}, index=profile_index)}
    with pytest.raises(ValueError):
        hash_profiles(profiles, pd.Series(["a", "b"], index=time_index))


def test_hash_sources_ignores_line_endings(tmp_path):
    unix, windows = tmp_path / "a" / "x.py", tmp_path / "b" / "x.py"
    for path, content in [(unix, b"a = 1\nb = 2\n"), (windows, b"a = 1\r\nb = 2\r\n")]:
        path.parent.mkdir()
        path.write_bytes(content)
    assert hash_sources([unix]) == hash_sources([windows])
    windows.write_bytes(b"a = 2\n")
    assert hash_sources([unix]) != hash_sources([windows])


def test_software_versions_contains_the_solver():
    versions = software_versions()
    assert {"python", "pandapower", "simbench", "pandas", "numba"} <= set(versions)


def test_git_state_without_repository(tmp_path):
    assert git_state(tmp_path) == {"commit": None, "dirty": None}


def test_run_id_is_unique_but_inputs_hash_is_stable(tmp_path):
    first = build_manifest(CONFIG, identity(), tmp_path, now=NOW)
    second = build_manifest(CONFIG, identity(), tmp_path, now=NOW)
    assert first["run_id"] != second["run_id"]
    assert first["run_id"].startswith("20300102T030405Z-")
    assert first["inputs_hash"] == second["inputs_hash"]
    assert first["baseline_id"] == identity().baseline_id


def test_limits_change_the_inputs_hash_but_not_the_baseline_id(tmp_path):
    changed = copy.deepcopy(CONFIG)
    changed["limits"]["u_max_pu"] = 1.04
    first = build_manifest(CONFIG, identity(), tmp_path)
    second = build_manifest(changed, identity(), tmp_path)
    assert first["inputs_hash"] != second["inputs_hash"]
    assert first["baseline_id"] == second["baseline_id"]


def test_lock_file_changes_the_inputs_hash(tmp_path):
    without = build_manifest(CONFIG, identity(), tmp_path)
    (tmp_path / "uv.lock").write_bytes(b"version = 1\n")
    with_lock = build_manifest(CONFIG, identity(), tmp_path)
    assert without["inputs_hash"] != with_lock["inputs_hash"]


def test_manifest_keeps_a_copy_of_the_config(tmp_path):
    config = copy.deepcopy(CONFIG)
    manifest = build_manifest(config, identity(), tmp_path)
    config["limits"]["u_max_pu"] = 9.0
    assert manifest["inputs"]["config"]["limits"]["u_max_pu"] == 1.05


def test_write_manifest_never_overwrites(tmp_path):
    manifest = build_manifest(CONFIG, identity(), tmp_path)
    path = write_manifest(manifest, tmp_path / "results")
    assert path == tmp_path / "results" / manifest["run_id"] / "manifest.json"
    assert json.loads(path.read_text(encoding="utf-8")) == manifest
    with pytest.raises(FileExistsError):
        write_manifest(manifest, tmp_path / "results")


def test_simbench_baseline_id_is_stable_across_time_steps():
    config = load_config(CONFIG_PATH)
    net, profiles = load_network(config["grid_code"])
    time_axis = net.profiles["load"]["time"]
    before = compute_baseline_identity(net, profiles, time_axis)
    apply_time_step(net, profiles, config["window"]["start_step"])
    pp.runpp(net)
    after = compute_baseline_identity(net, profiles, time_axis)
    assert after.baseline_id == before.baseline_id
