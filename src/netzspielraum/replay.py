"""Counter checks on the same effective inputs as a stored run.

Configuration and scenario are taken from the manifest of the run, never from
the current config files.
"""

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from netzspielraum.analysis import Run, load_run
from netzspielraum.capacity import add_connection, find_capacity, set_connection_power
from netzspielraum.grid import apply_time_step
from netzspielraum.manifest import compute_baseline_identity
from netzspielraum.scenarios import Scenario, materialize_scenario
from netzspielraum.solver import solve_state

RECHECK_COLUMNS = [
    "bus",
    "step",
    "factor",
    "tolerance_u_pu",
    "capacity_mw",
    "stored_capacity_mw",
    "limited_by",
]


@dataclass(frozen=True)
class ReplayInputs:
    """A stored run with its effective inputs, without a new connection."""

    run: Run
    net: object
    profiles: dict
    time_axis: pd.Series
    baseline_id: str
    scenario: Scenario | None


def scenario_from_record(record: Mapping) -> Scenario:
    """Restore the scenario stored in a manifest and verify its fingerprint."""
    assumptions = record["assumptions"]
    scenario = Scenario(
        record["name"],
        float(assumptions["ext_grid_vm_pu"]),
        float(assumptions["sgen_cos_phi"]),
        float(assumptions["noise_tolerance_p_mw"]),
    )
    if (
        scenario.assumptions != dict(assumptions)
        or scenario.fingerprint != record["fingerprint"]
    ):
        raise ValueError("Stored scenario cannot be restored by this code")
    return scenario


def load_run_inputs(run_dir: Path, load_inputs: Callable) -> ReplayInputs:
    """Load a run and rebuild the inputs it was computed with.

    load_inputs(grid_code) returns (net, profiles, time_axis), freshly loaded,
    unsliced and without a new plant.
    """
    run_dir = Path(run_dir)
    run = load_run(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    net, profiles, time_axis = load_inputs(run.config["grid_code"])
    scenario = None
    if "scenario" in run.config:
        scenario = scenario_from_record(run.config["scenario"])
        materialized = materialize_scenario(net, profiles, scenario)
        net, profiles = materialized.net, materialized.profiles

    identity = compute_baseline_identity(net, profiles, time_axis)
    if identity.baseline_id != manifest["baseline_id"]:
        raise ValueError(
            "Inputs, code or packages differ from the run: baseline_id "
            f"{identity.baseline_id[:12]} != {manifest['baseline_id'][:12]}"
        )
    return ReplayInputs(run, net, profiles, time_axis, identity.baseline_id, scenario)


def recheck_tolerance(
    inputs: ReplayInputs, bus: int, factors: Sequence[float]
) -> pd.DataFrame:
    """Repeat the export search of violated steps with scaled voltage tolerance.

    factors are multiples of the tolerance of the run. The loading tolerance is
    unchanged. A factor of 1 must reproduce the stored relative capacity.
    """
    config = inputs.run.config
    cos_phi = float(config["capacity"]["cos_phi"])
    tolerance_u_pu = float(config["limits"]["worsening_tolerance_u_pu"])
    table = inputs.run.table
    selected = table[
        (table.bus == bus)
        & (table.direction == "export")
        & (table.baseline_status == "violated")
    ]

    net = copy.deepcopy(inputs.net)
    connection = add_connection(net, bus)
    rows = []
    for step, stored_mw in zip(
        selected.step, selected.relative_capacity_mw, strict=True
    ):
        apply_time_step(net, inputs.profiles, step)
        set_connection_power(net, connection, "export", 0.0, cos_phi)
        baseline = solve_state(net)
        for factor in factors:
            limits = config["limits"] | {
                "worsening_tolerance_u_pu": factor * tolerance_u_pu
            }
            result = find_capacity(
                net, connection, "export", baseline, config | {"limits": limits}
            )
            capacity_mw = result.relative_capacity_mw
            if factor == 1.0 and (
                capacity_mw is None
                or not np.isclose(capacity_mw, stored_mw, rtol=0.0, atol=1e-9)
            ):
                raise ValueError(
                    f"Bus {bus}, step {step}: recomputed {capacity_mw} MW, "
                    f"stored {stored_mw} MW"
                )
            rejection = result.rejection
            limited_by = "search_limit"
            if rejection is not None:
                limited_by = (
                    f"{rejection.kind} {rejection.element_type} "
                    f"{rejection.element_index}"
                )
            rows.append(
                {
                    "bus": bus,
                    "step": step,
                    "factor": factor,
                    "tolerance_u_pu": factor * tolerance_u_pu,
                    "capacity_mw": capacity_mw,
                    "stored_capacity_mw": stored_mw,
                    "limited_by": limited_by,
                }
            )
    return pd.DataFrame(rows, columns=RECHECK_COLUMNS)
