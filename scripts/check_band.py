"""Probe selected cases of a run: check_band.py [RUN_DIR], default latest."""

import sys

import pandas as pd

from netzspielraum.gapcheck import run_gapcheck, summarize_findings
from netzspielraum.grid import load_config, load_network
from netzspielraum.replay import load_run_inputs
from netzspielraum.runner import find_latest_run


def load_inputs(grid_code):
    """Load the net with its profiles and time axis, as the capacity run does."""
    net, profiles = load_network(grid_code)
    return net, profiles, net.profiles["load"]["time"]


settings = load_config("config/gapcheck.yaml")
run_dir = sys.argv[1] if len(sys.argv) > 1 else find_latest_run("results")
inputs = load_run_inputs(run_dir, load_inputs)
scenario_id = None if inputs.scenario is None else inputs.scenario.scenario_id
print(f"Run: {run_dir}, scenario: {scenario_id}")

out_dir = run_gapcheck(
    run_dir,
    lambda: (inputs.net, inputs.profiles, inputs.time_axis),
    settings,
    ".",
)
cases = pd.read_csv(out_dir / "cases.csv")
selection = pd.read_csv(out_dir / "selection.csv")

print("\n=== Selected cases per category ===")
print(
    selection.pivot(
        index="category", columns=["bus", "direction"], values="n_cases"
    ).to_string()
)
print("\n=== Findings ===")
print(summarize_findings(cases).to_string(index=False))

flagged = cases[
    cases.physical_gap.eq(True)
    | cases.numerical_gap.eq(True)
    | cases.ends_reproduced.eq(False)
    | cases.contradicts_capacity.eq(True)
]
if len(flagged):
    print(f"\n{len(flagged)} flagged cases, see cases.csv. First ones:")
    print(flagged.head(20).to_string(index=False))
else:
    print("\nNo gap observed in the tested cases at this raster resolution.")
print(f"\nFiles: {out_dir}")
