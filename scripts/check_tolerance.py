"""Dependence of relative export capacity on the tolerance: RUN_DIR required."""

import secrets
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from netzspielraum.grid import load_network
from netzspielraum.replay import load_run_inputs, recheck_tolerance

TOLERANCE_FACTORS = (0.0, 0.5, 1.0)  # multiples of the tolerance of the run


def load_inputs(grid_code):
    """Load the net with its profiles and time axis, as the capacity run does."""
    net, profiles = load_network(grid_code)
    return net, profiles, net.profiles["load"]["time"]


if len(sys.argv) != 2:
    raise SystemExit("Usage: check_tolerance.py RUN_DIR")
run_dir = Path(sys.argv[1])
inputs = load_run_inputs(run_dir, load_inputs)
scenario_id = None if inputs.scenario is None else inputs.scenario.scenario_id
print(f"Run: {inputs.run.run_id}, scenario: {scenario_id}")

parts = []
for bus in inputs.run.config["capacity"]["connection_buses"]:
    checked = recheck_tolerance(inputs, bus, TOLERANCE_FACTORS)
    print(f"\n=== Bus {bus} ===")
    if checked.empty:
        print("No steps with a violated base case.")
        continue
    print(checked.groupby("factor").capacity_mw.describe().round(3))
    print(checked.groupby(["factor", "limited_by"]).size())
    parts.append(checked)

if parts:
    now = datetime.now(UTC)
    name = f"{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    out_dir = run_dir / "tolerance_check" / name
    out_dir.mkdir(parents=True, exist_ok=False)
    table = pd.concat(parts, ignore_index=True)
    table.insert(0, "run_id", inputs.run.run_id)
    table.to_csv(out_dir / "results.csv", index=False)
    print(f"\nFiles: {out_dir}")
