"""Compute the free capacity for the configured week and connection buses."""

import json
from pathlib import Path

import pandas as pd

from netzspielraum.grid import load_config, load_network
from netzspielraum.runner import SUMMARY_FILE, execute_run

config = load_config("config/demo.yaml")


def load_inputs():
    """Load a fresh net with its profiles and time axis."""
    net, profiles = load_network(config["grid_code"])
    return net, profiles, net.profiles["load"]["time"]


run_dir = execute_run(config, load_inputs, Path("results"), Path("."))
summary = json.loads((run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))

for entry in summary["buses"]:
    table = pd.read_parquet(run_dir / f"capacity_bus_{entry['bus']}.parquet")
    print(f"\n=== Bus {entry['bus']} ({entry['runtime_s']:.0f} s) ===")
    print(table.groupby(["direction", "baseline_status"]).size())
    print(table.groupby("direction").absolute_capacity_mw.describe().round(2))
    print(table.groupby(["direction", "search_status"]).size())
    print("Search power flows:", entry["n_search_power_flows"])

print("\nBase case power flows:", summary["n_baseline_power_flows"])
print("Results:", run_dir)
