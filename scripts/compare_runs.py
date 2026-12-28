"""Compare two capacity runs row by row: compare_runs.py OLD_DIR NEW_DIR."""

import sys

import pandas as pd

from netzspielraum.analysis import load_run
from netzspielraum.grid import load_network
from netzspielraum.solver import describe_scope

KEYS = ["bus", "step", "direction"]
COLUMNS = [
    "baseline_status",
    "baseline_element_index",
    "search_status",
    "absolute_capacity_mw",
    "relative_capacity_mw",
    "p_first_rejected_mw",
    "limit_element_type",
    "limit_element_index",
    "limit_value",
]

old, new = load_run(sys.argv[1]), load_run(sys.argv[2])
net, _ = load_network(new.config["grid_code"])
for label, run in (("old", old), ("new", new)):
    levels = run.config["limits"].get("u_check_vn_kv", "all")
    print(f"{label}: {run.run_id}, checked voltage levels in kV: {levels}")
    print("  scope:", describe_scope(net, run.config["limits"]))

both = old.table.merge(
    new.table, on=KEYS, suffixes=("_old", "_new"), validate="one_to_one"
)
differs = pd.DataFrame(index=both.index)
for column in COLUMNS:
    a, b = both[f"{column}_old"], both[f"{column}_new"]
    equal = (a == b).fillna(False) | (a.isna() & b.isna())
    differs[column] = ~equal.astype(bool)

print(f"\nCompared rows: {len(both)} of {len(old.table)} and {len(new.table)}")
print("Differing rows per bus and direction:")
print(differs.groupby([both.bus, both.direction]).sum().T.to_string())

changed = differs.any(axis=1)
if changed.any():
    columns = KEYS + [
        f"{column}_{suffix}"
        for column in differs.columns[differs.any()]
        for suffix in ("old", "new")
    ]
    print(f"\n{changed.sum()} rows differ, first ones:")
    print(both.loc[changed, columns].head(20).to_string(index=False))
else:
    print("\nNo differences.")
