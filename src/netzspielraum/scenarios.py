"""Operating scenarios for the base case: external voltage and generator Q.

A scenario is materialized into a copy of the net and of the full profiles
before the baseline_id is computed and before a window is cut. Everything that
changes the physics is therefore part of the baseline_id. Changing the net
after apply_time_step would not be.

The scenarios are model sensitivities, not operating recommendations.
"""

import copy
import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from netzspielraum.manifest import canonical_json

P_KEY = ("sgen", "p_mw")
Q_KEY = ("sgen", "q_mvar")


@dataclass(frozen=True)
class Scenario:
    """Assumptions of one variant. name is a label without physical meaning."""

    name: str
    ext_grid_vm_pu: float
    sgen_cos_phi: float
    noise_tolerance_p_mw: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.ext_grid_vm_pu) and self.ext_grid_vm_pu > 0):
            raise ValueError("ext_grid_vm_pu must be a positive number")
        if not 0.0 < self.sgen_cos_phi <= 1.0:
            raise ValueError("sgen_cos_phi must be in (0, 1]")
        if not self.noise_tolerance_p_mw >= 0:
            raise ValueError("noise_tolerance_p_mw must not be negative")

    @property
    def assumptions(self) -> dict:
        """Everything that defines the scenario, without its name."""
        return {
            "ext_grid_vm_pu": self.ext_grid_vm_pu,
            "sgen_cos_phi": self.sgen_cos_phi,
            "sgen_reactive_mode": "underexcited",
            "noise_tolerance_p_mw": self.noise_tolerance_p_mw,
        }

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(canonical_json(self.assumptions).encode()).hexdigest()

    @property
    def scenario_id(self) -> str:
        return f"{self.name}-{self.fingerprint[:8]}"


@dataclass(frozen=True)
class MaterializedScenario:
    """Effective inputs of a scenario, without a new connection.

    sgen_indices are the generators whose reactive power is set. flagged lists
    negative active power beyond the noise tolerance: step, sgen, p_mw.
    """

    scenario: Scenario
    net: object
    profiles: dict
    sgen_indices: tuple[int, ...]
    flagged: pd.DataFrame


def read_scenarios(config: Mapping) -> dict[str, Scenario]:
    """Build the scenarios of a config. There are no default values."""
    tolerance = float(config["noise_tolerance_p_mw"])
    return {
        name: Scenario(
            name,
            float(values["ext_grid_vm_pu"]),
            float(values["sgen_cos_phi"]),
            tolerance,
        )
        for name, values in config["scenarios"].items()
    }


def materialize_scenario(
    net, profiles: Mapping, scenario: Scenario
) -> MaterializedScenario:
    """Return copies of net and profiles with the scenario applied.

    Pass the net without the new connection and the unsliced profiles. The
    reactive power is set for all in-service sgen with an active power profile:
    absorbing (negative q_mvar) at positive feed-in, otherwise zero. The active
    power profiles stay unchanged.
    """
    effective_net = copy.deepcopy(net)
    effective = {key: frame.copy() for key, frame in profiles.items()}

    grids = effective_net.ext_grid.index[effective_net.ext_grid.in_service]
    if len(grids) != 1:
        raise ValueError(f"Expected one external grid in service, got {len(grids)}")
    effective_net.ext_grid.loc[grids, "vm_pu"] = scenario.ext_grid_vm_pu

    p_mw = effective[P_KEY]
    unknown = p_mw.columns.difference(effective_net.sgen.index)
    if not unknown.empty:
        raise KeyError(f"Unknown sgen indices: {list(unknown)}")
    selected = [i for i in p_mw.columns if bool(effective_net.sgen.in_service.at[i])]
    feed_in = p_mw[selected]
    if feed_in.isna().any().any():
        raise ValueError("Missing values in the sgen active power profile")

    q_per_p = math.tan(math.acos(scenario.sgen_cos_phi))
    # adding 0.0 turns -0.0 into 0.0
    q_mvar = feed_in.clip(lower=0.0) * -q_per_p + 0.0
    existing = effective.get(Q_KEY)
    if existing is None or existing.shape[1] == 0:
        effective[Q_KEY] = q_mvar
    else:
        if not existing.index.equals(p_mw.index):
            raise ValueError("Time axes of the sgen profiles differ")
        existing = existing.astype("float64")
        for index in selected:
            existing[index] = q_mvar[index]
        effective[Q_KEY] = existing

    flagged = pd.DataFrame(
        [
            {"step": step, "sgen": int(index), "p_mw": float(value)}
            for index in selected
            for step, value in feed_in[index][
                feed_in[index] < -scenario.noise_tolerance_p_mw
            ].items()
        ],
        columns=["step", "sgen", "p_mw"],
    )
    return MaterializedScenario(
        scenario,
        effective_net,
        effective,
        tuple(int(i) for i in selected),
        flagged,
    )
