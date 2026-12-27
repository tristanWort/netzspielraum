"""Compute the free capacity for the configured week and connection buses."""

import time
from pathlib import Path

from netzspielraum.capacity import run_capacity
from netzspielraum.grid import load_config, load_network, slice_profiles

config = load_config("config/demo.yaml")
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

for bus in config["capacity"]["connection_buses"]:
    net, profiles = load_network(config["grid_code"])
    week = slice_profiles(profiles, **config["window"])

    started = time.perf_counter()
    table = run_capacity(net, week, bus, config)
    runtime_s = time.perf_counter() - started
    table.to_parquet(output_dir / f"capacity_bus_{bus}.parquet", index=False)

    print(f"\n=== Bus {bus} ({runtime_s:.0f} s) ===")
    print("Share of steps with base violation:", table.base_violation.mean().round(3))
    print(table.groupby("direction").capacity_mw.describe().round(2))
    print(table.groupby(["direction", "limit_kind"]).size())
