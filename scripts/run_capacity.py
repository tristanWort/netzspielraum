"""Compute the free capacity: run_capacity.py [SCENARIO].

Without a scenario name the loaded SimBench inputs are used unchanged.
"""

import json
import sys
from pathlib import Path

import pandas as pd

from netzspielraum.grid import load_config, load_network
from netzspielraum.runner import FLAGGED_FILE, SUMMARY_FILE, execute_run
from netzspielraum.scenarios import read_scenarios

config = load_config("config/demo.yaml")


def load_inputs():
    """Load a fresh net with its profiles and time axis."""
    net, profiles = load_network(config["grid_code"])
    return net, profiles, net.profiles["load"]["time"]


scenario = None
if len(sys.argv) > 2:
    raise SystemExit("Usage: run_capacity.py [SCENARIO]")
if len(sys.argv) == 2:
    scenarios = read_scenarios(load_config("config/scenarios.yaml"))
    if sys.argv[1] not in scenarios:
        raise SystemExit(f"Unknown scenario, choose from {sorted(scenarios)}")
    scenario = scenarios[sys.argv[1]]

run_dir = execute_run(config, load_inputs, Path("results"), Path("."), scenario)
summary = json.loads((run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))

for entry in summary["buses"]:
    table = pd.read_parquet(run_dir / f"capacity_bus_{entry['bus']}.parquet")
    print(f"\n=== Bus {entry['bus']} ({entry['runtime_s']:.0f} s) ===")
    print(table.groupby(["direction", "baseline_status"]).size())
    print(table.groupby("direction").absolute_capacity_mw.describe().round(2))
    print(table.groupby(["direction", "search_status"]).size())
    print("Search power flows:", entry["n_search_power_flows"])

print("\nScenario:", summary["scenario_id"])
if scenario is not None:
    print(
        f"Flagged negative sgen values (full year): "
        f"{summary['n_flagged_sgen_values']}, see {run_dir / FLAGGED_FILE}"
    )
print("Base case power flows:", summary["n_baseline_power_flows"])
print("Results:", run_dir)
