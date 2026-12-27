"""Search the free capacity of a new connection for each time step."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandapower as pp
import pandas as pd

from netzspielraum.grid import apply_time_step
from netzspielraum.solver import (
    NetState,
    check_against_baseline,
    check_state,
    solve_state,
)

DIRECTIONS = ("import", "export")


@dataclass(frozen=True)
class Connection:
    """Element indices of the new plant in the net."""

    load_index: int
    sgen_index: int


@dataclass(frozen=True)
class CapacityResult:
    """Largest admissible power and what limits it.

    kind is the violation at the first inadmissible power found, or
    "search_limit" (p_max_mw is admissible) or "no_baseline".
    """

    p_mw: float
    kind: str
    element_type: str | None = None
    element_index: int | None = None
    value: float | None = None


def add_connection(net, bus: int) -> Connection:
    """Add a load and an sgen with zero power at the connection bus (in place)."""
    load_index = pp.create_load(net, bus, p_mw=0.0, q_mvar=0.0)
    sgen_index = pp.create_sgen(net, bus, p_mw=0.0, q_mvar=0.0)
    return Connection(int(load_index), int(sgen_index))


def set_connection_power(
    net, connection: Connection, direction: str, p_mw: float, cos_phi: float
) -> None:
    """Set the power of one direction, the other one to zero (in place).

    Below cos_phi = 1 the plant absorbs reactive power in both directions.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    if p_mw < 0:
        raise ValueError("p_mw must not be negative")
    if not 0.0 < cos_phi <= 1.0:
        raise ValueError("cos_phi must be in (0, 1]")

    q_mvar = p_mw * math.tan(math.acos(cos_phi))
    is_import = direction == "import"
    load = connection.load_index
    sgen = connection.sgen_index
    net.load.loc[load, "p_mw"] = p_mw if is_import else 0.0
    net.load.loc[load, "q_mvar"] = q_mvar if is_import else 0.0
    net.sgen.loc[sgen, "p_mw"] = 0.0 if is_import else p_mw
    net.sgen.loc[sgen, "q_mvar"] = 0.0 if is_import else -q_mvar


def find_capacity(
    net,
    connection: Connection,
    direction: str,
    baseline: NetState,
    config: Mapping,
) -> CapacityResult:
    """Bisect for the largest admissible power in one direction.

    Assumes that all powers below an admissible one are admissible, too.
    config requires the sections "limits" and "capacity". The net keeps the
    last tried power.
    """
    p_max_mw = float(config["capacity"]["p_max_mw"])
    tolerance_p_mw = float(config["capacity"]["tolerance_p_mw"])
    cos_phi = float(config["capacity"]["cos_phi"])
    if not p_max_mw > 0 or not tolerance_p_mw > 0:
        raise ValueError("p_max_mw and tolerance_p_mw must be positive")
    if baseline.failure is not None:
        return CapacityResult(0.0, "no_baseline")

    def check(p_mw):
        set_connection_power(net, connection, direction, p_mw, cos_phi)
        return check_against_baseline(net, baseline, config["limits"])

    first_violation = check(p_max_mw)
    if first_violation.allowed:
        return CapacityResult(p_max_mw, "search_limit")

    low_mw, high_mw = 0.0, p_max_mw
    while high_mw - low_mw > tolerance_p_mw:
        mid_mw = (low_mw + high_mw) / 2
        result = check(mid_mw)
        if result.allowed:
            low_mw = mid_mw
        else:
            high_mw, first_violation = mid_mw, result

    return CapacityResult(
        low_mw,
        first_violation.kind,
        first_violation.element_type,
        first_violation.element_index,
        first_violation.value,
    )


def run_capacity(net, profiles: dict, bus: int, config: Mapping) -> pd.DataFrame:
    """Return one row per time step and direction for one connection bus.

    The time steps are taken from the profile index. The net is modified,
    so load a fresh one for every connection bus.
    """
    connection = add_connection(net, bus)
    cos_phi = float(config["capacity"]["cos_phi"])
    steps = next(iter(profiles.values())).index

    rows = []
    for step in steps:
        apply_time_step(net, profiles, step)
        set_connection_power(net, connection, "import", 0.0, cos_phi)
        baseline = solve_state(net)
        base_violation = not check_state(baseline, config["limits"]).allowed
        for direction in DIRECTIONS:
            result = find_capacity(net, connection, direction, baseline, config)
            rows.append(
                {
                    "bus": bus,
                    "step": step,
                    "direction": direction,
                    "capacity_mw": result.p_mw,
                    "base_violation": base_violation,
                    "limit_kind": result.kind,
                    "limit_element_type": result.element_type,
                    "limit_element_index": result.element_index,
                    "limit_value": result.value,
                }
            )

    table = pd.DataFrame(rows)
    table["limit_element_index"] = table["limit_element_index"].astype("Int64")
    return table
