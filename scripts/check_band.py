"""Probe selected cases of a run: check_band.py [RUN_DIR], default latest."""

import json
import sys
from pathlib import Path

import pandas as pd

from netzspielraum.gapcheck import run_gapcheck, summarize_findings
from netzspielraum.grid import load_config, load_network
from netzspielraum.runner import find_latest_run

settings = load_config("config/gapcheck.yaml")
run_dir = sys.argv[1] if len(sys.argv) > 1 else find_latest_run("results")
manifest_text = (Path(run_dir) / "manifest.json").read_text(encoding="utf-8")
grid_code = json.loads(manifest_text)["inputs"]["config"]["grid_code"]


def load_inputs():
    """Load the net with its profiles and time axis, as the capacity run does."""
    net, profiles = load_network(grid_code)
    return net, profiles, net.profiles["load"]["time"]


out_dir = run_gapcheck(run_dir, load_inputs, settings, ".")
cases = pd.read_csv(out_dir / "cases.csv")
selection = pd.read_csv(out_dir / "selection.csv")

print(f"Run: {run_dir}")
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
