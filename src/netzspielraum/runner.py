"""Run the capacity search for all connection buses and store the results.

Every run gets its own directory results/<run_id>/ with the manifest, one
Parquet file per bus and, written last, a summary. A directory without summary
belongs to an interrupted run.

A scenario is materialized right after loading, so the base cases, the capacity
search and the baseline_id all use the same effective inputs. Its assumptions
are stored in the manifest under inputs.config.scenario.
"""

import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from netzspielraum.baseline import BaselineCache
from netzspielraum.capacity import run_capacity
from netzspielraum.grid import slice_profiles
from netzspielraum.manifest import (
    build_manifest,
    compute_baseline_identity,
    hash_network,
    hash_profiles,
    write_manifest,
)
from netzspielraum.scenarios import Scenario, materialize_scenario

# 1 was one file per bus directly in results/
RESULT_FORMAT_VERSION = 2
SUMMARY_FILE = "run_summary.json"
FLAGGED_FILE = "flagged_sgen.csv"


def execute_run(
    config: Mapping,
    load_inputs: Callable,
    results_dir: Path,
    repo_dir: Path,
    scenario: Scenario | None = None,
) -> Path:
    """Compute all connection buses with shared base cases.

    load_inputs returns (net, profiles, time_axis), freshly loaded, unsliced
    and without a new plant. Without a scenario these inputs are used as they
    are. Returns the run directory.
    """
    buses = config["capacity"]["connection_buses"]
    if len(set(buses)) != len(buses):
        raise ValueError(f"Duplicate connection buses: {buses}")
    if "scenario" in config:
        raise ValueError("Pass the scenario as argument, not in the config")

    def load_effective():
        net, profiles, time_axis = load_inputs()
        if scenario is None:
            return net, profiles, time_axis, None
        result = materialize_scenario(net, profiles, scenario)
        return result.net, result.profiles, time_axis, result

    net, profiles, time_axis, materialized = load_effective()
    identity = compute_baseline_identity(net, profiles, time_axis)
    cache = BaselineCache(net, profiles, time_axis)

    run_config = dict(config)
    if materialized is not None:
        run_config["scenario"] = {
            "scenario_id": scenario.scenario_id,
            "name": scenario.name,
            "fingerprint": scenario.fingerprint,
            "assumptions": scenario.assumptions,
            "sgen_indices": list(materialized.sgen_indices),
        }
    manifest = build_manifest(run_config, identity, repo_dir)
    run_dir = write_manifest(manifest, results_dir).parent
    if materialized is not None:
        materialized.flagged.to_csv(run_dir / FLAGGED_FILE, index=False)

    def get_baseline(step):
        return cache.get(step, identity.baseline_id)

    entries = []
    for bus in buses:
        net, profiles, _, _ = load_effective()
        if (
            hash_network(net, profiles) != identity.inputs["network_hash"]
            or hash_profiles(profiles, time_axis) != identity.inputs["profiles_hash"]
        ):
            raise ValueError("Loaded inputs differ from the base case inputs")
        window = slice_profiles(profiles, **config["window"])

        started = time.perf_counter()
        table = run_capacity(net, window, bus, config, get_baseline)
        runtime_s = time.perf_counter() - started

        table.insert(0, "run_id", manifest["run_id"])
        stamps = time_axis.loc[table.step].to_numpy()
        table.insert(table.columns.get_loc("step") + 1, "timestamp", stamps)
        table.to_parquet(run_dir / f"capacity_bus_{bus}.parquet", index=False)
        entries.append(
            {
                "bus": bus,
                "rows": len(table),
                "runtime_s": round(runtime_s, 1),
                "n_search_power_flows": int(table.n_probes.sum()),
                "n_failed_probes": int(table.n_failed_probes.sum()),
            }
        )

    summary = {
        "result_format_version": RESULT_FORMAT_VERSION,
        "run_id": manifest["run_id"],
        "scenario_id": None if scenario is None else scenario.scenario_id,
        "n_flagged_sgen_values": (
            None if materialized is None else len(materialized.flagged)
        ),
        "n_baseline_power_flows": cache.n_solved,
        "buses": entries,
    }
    text = json.dumps(summary, indent=2)
    (run_dir / SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")
    return run_dir


def find_latest_run(results_dir: Path) -> Path:
    """Return the newest complete run. run_id starts with the UTC time."""
    runs = [path.parent for path in Path(results_dir).glob(f"*/{SUMMARY_FILE}")]
    if not runs:
        raise FileNotFoundError(f"No complete run in {results_dir}")
    return max(runs, key=lambda path: path.name)
