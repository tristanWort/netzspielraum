"""Summarise the limiting elements in the capacity results."""

import pandas as pd

from netzspielraum.grid import load_config
from netzspielraum.runner import find_latest_run

run_dir = find_latest_run("results")
print("Run:", run_dir.name)
config = load_config("config/demo.yaml")
columns = ["direction", "limit_kind", "limit_element_type", "limit_element_index"]

for bus in config["capacity"]["connection_buses"]:
    table = pd.read_parquet(run_dir / f"capacity_bus_{bus}.parquet")
    export = table[table.direction == "export"]
    near_zero = export.capacity_mw <= config["capacity"]["tolerance_p_mw"]

    print(f"\n=== Bus {bus} ===")
    print(table.groupby(columns).size())
    print("Export near zero:", near_zero.sum())
    print("... with base violation:", (near_zero & export.base_violation).sum())
    print(export.groupby("base_violation").capacity_mw.describe().round(2))
