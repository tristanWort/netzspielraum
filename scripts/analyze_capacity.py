"""Evaluate a capacity run: the latest one or the directory given as argument."""

import sys

from netzspielraum.analysis import build_report, load_run, write_report
from netzspielraum.runner import find_latest_run

run_dir = sys.argv[1] if len(sys.argv) > 1 else find_latest_run("results")
run = load_run(run_dir)
report = build_report(run)

print(f"Run: {run.run_id} ({len(run.table)} rows)")
for name, frame in report.items():
    print(f"\n=== {name} ===")
    print(frame.round(4).to_string(index=False) if len(frame) else "no cases")

paths = write_report(report, f"{run_dir}/analysis")
print(f"\nCSV files: {paths[0].parent}")
