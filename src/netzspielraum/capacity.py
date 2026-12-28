"""Search the free capacity of a new connection for each time step.

Two results are kept apart:

* absolute capacity: band from zero within the absolute limits. It only exists
  if the base case is clean.
* relative capacity: additional power that neither creates a new violation nor
  worsens an existing one. It exists for every solved base case.

For a clean base case both are identical, so one search per direction is enough.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import pandapower as pp
import pandas as pd

from netzspielraum.grid import apply_time_step
from netzspielraum.solver import (
    LimitCheck,
    NetState,
    check_against_baseline,
    check_state,
    solve_state,
)

DIRECTIONS = ("import", "export")
BASELINE_STATUSES = ("clean", "violated", "failed")
# "request_limit" and "non_monotonic" are reserved, nothing produces them yet
SEARCH_STATUSES = (
    "physical_limit",
    "search_limit",
    "request_limit",
    "numerical_limit",
    "no_baseline",
    "non_monotonic",
)
# Rejection kinds without a usable power flow result
NUMERICAL_KINDS = ("not_converged", "no_result")


@dataclass(frozen=True)
class Connection:
    """Element indices of the new plant in the net."""

    load_index: int
    sgen_index: int


@dataclass(frozen=True)
class Baseline:
    """State without the new plant.

    kind and element describe the worst violation ("violated") or the reason
    for the missing result ("failed"). All of them are None if "clean".
    """

    status: str
    kind: str | None = None
    element_type: str | None = None
    element_index: int | None = None
    value: float | None = None


@dataclass(frozen=True)
class CapacityResult:
    """Outcome of the search in one direction.

    p_last_allowed_mw and p_first_rejected_mw are powers that were actually
    tested. 0 MW counts as tested: it is the base case itself. rejection is the
    check at p_first_rejected_mw. It is a physical limit only if search_status
    is "physical_limit". n_probes does not include the base case.
    """

    baseline_status: str
    search_status: str
    p_last_allowed_mw: float | None = None
    p_first_rejected_mw: float | None = None
    rejection: LimitCheck | None = None
    n_probes: int = 0
    n_failed_probes: int = 0

    @property
    def absolute_capacity_mw(self) -> float | None:
        """None means "no admissible band from zero", not 0 MW."""
        return self.p_last_allowed_mw if self.baseline_status == "clean" else None

    @property
    def relative_capacity_mw(self) -> float | None:
        return self.p_last_allowed_mw


@dataclass(frozen=True)
class LimitDetail:
    """Numbers behind a physical rejection, all in the given unit.

    tolerance is set only if the element already violated the same limit in
    the base case. Then base_value +/- tolerance was the admissible bound.
    """

    value: float
    threshold: float
    base_value: float
    tolerance: float | None
    unit: str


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


def classify_baseline(state: NetState, limits: Mapping[str, float]) -> Baseline:
    """Classify a solved base case as clean, violated or failed."""
    check = state.failure or check_state(state, limits)
    if check.allowed:
        return Baseline("clean")
    return Baseline(
        "failed" if state.failure is not None else "violated",
        check.kind,
        check.element_type,
        check.element_index,
        check.value,
    )


def describe_limit(
    rejection: LimitCheck, baseline: NetState, limits: Mapping[str, float]
) -> LimitDetail:
    """Collect limit, base value and tolerance for a physical rejection."""
    index = rejection.element_index
    if rejection.kind == "overload":
        base_value = baseline.loading_percent[(rejection.element_type, index)]
        threshold = float(limits["max_loading_percent"])
        tolerance = float(limits["worsening_tolerance_loading_percent"])
        pre_violated = base_value > threshold
        unit = "loading_percent"
    elif rejection.kind in ("overvoltage", "undervoltage"):
        is_over = rejection.kind == "overvoltage"
        base_value = baseline.u_pu[index]
        threshold = float(limits["u_max_pu" if is_over else "u_min_pu"])
        tolerance = float(limits["worsening_tolerance_u_pu"])
        pre_violated = base_value > threshold if is_over else base_value < threshold
        unit = "u_pu"
    else:
        raise ValueError(f"Not a physical limit: {rejection.kind}")
    return LimitDetail(
        rejection.value,
        threshold,
        base_value,
        tolerance if pre_violated else None,
        unit,
    )


def find_capacity(
    net,
    connection: Connection,
    direction: str,
    baseline: NetState,
    config: Mapping,
) -> CapacityResult:
    """Bisect for the largest admissible power in one direction.

    Assumes that all powers below an admissible one are admissible, too. Gaps
    are not detected here. A probe without a result counts as rejected. If such
    a probe ends up as the upper bound, only a lower bound is known
    ("numerical_limit"). config requires the sections "limits" and "capacity".
    The net keeps the last tried power.
    """
    p_max_mw = float(config["capacity"]["p_max_mw"])
    tolerance_p_mw = float(config["capacity"]["tolerance_p_mw"])
    cos_phi = float(config["capacity"]["cos_phi"])
    if not p_max_mw > 0 or not tolerance_p_mw > 0:
        raise ValueError("p_max_mw and tolerance_p_mw must be positive")

    baseline_status = classify_baseline(baseline, config["limits"]).status
    if baseline_status == "failed":
        return CapacityResult(baseline_status, "no_baseline")

    n_probes = 0
    n_failed_probes = 0

    def check(p_mw):
        nonlocal n_probes, n_failed_probes
        set_connection_power(net, connection, direction, p_mw, cos_phi)
        result = check_against_baseline(net, baseline, config["limits"])
        n_probes += 1
        n_failed_probes += result.kind in NUMERICAL_KINDS
        return result

    rejection = check(p_max_mw)
    if rejection.allowed:
        return CapacityResult(
            baseline_status, "search_limit", p_max_mw, n_probes=n_probes
        )

    low_mw, high_mw = 0.0, p_max_mw
    while high_mw - low_mw > tolerance_p_mw:
        mid_mw = (low_mw + high_mw) / 2
        result = check(mid_mw)
        if result.allowed:
            low_mw = mid_mw
        else:
            high_mw, rejection = mid_mw, result

    is_numerical = rejection.kind in NUMERICAL_KINDS
    return CapacityResult(
        baseline_status,
        "numerical_limit" if is_numerical else "physical_limit",
        low_mw,
        high_mw,
        rejection,
        n_probes,
        n_failed_probes,
    )


_UNITS = {
    "overvoltage": "u_pu",
    "undervoltage": "u_pu",
    "overload": "loading_percent",
}
_FLOAT_COLUMNS = (
    "baseline_value",
    "absolute_capacity_mw",
    "relative_capacity_mw",
    "p_last_allowed_mw",
    "p_first_rejected_mw",
    "limit_value",
    "limit_threshold",
    "limit_base_value",
    "limit_tolerance",
    "capacity_mw",
)
_STRING_COLUMNS = (
    "baseline_kind",
    "baseline_element_type",
    "baseline_unit",
    "rejection_kind",
    "limit_element_type",
    "limit_unit",
)
_INTEGER_COLUMNS = ("baseline_element_index", "limit_element_index")


def _build_row(
    result: CapacityResult,
    baseline: Baseline,
    state: NetState,
    limits: Mapping[str, float],
) -> dict:
    """Flatten one search result into table columns."""
    rejection = result.rejection
    detail = None
    if result.search_status == "physical_limit":
        detail = describe_limit(rejection, state, limits)
    rejection_kind = rejection.kind if rejection else None
    return {
        "baseline_status": baseline.status,
        "baseline_kind": baseline.kind,
        "baseline_element_type": baseline.element_type,
        "baseline_element_index": baseline.element_index,
        "baseline_value": baseline.value,
        "baseline_unit": _UNITS.get(baseline.kind),
        "absolute_capacity_mw": result.absolute_capacity_mw,
        "relative_capacity_mw": result.relative_capacity_mw,
        "search_status": result.search_status,
        "p_last_allowed_mw": result.p_last_allowed_mw,
        "p_first_rejected_mw": result.p_first_rejected_mw,
        "rejection_kind": rejection_kind,
        "limit_element_type": rejection.element_type if rejection else None,
        "limit_element_index": rejection.element_index if rejection else None,
        "limit_value": detail.value if detail else None,
        "limit_threshold": detail.threshold if detail else None,
        "limit_base_value": detail.base_value if detail else None,
        "limit_tolerance": detail.tolerance if detail else None,
        "limit_unit": detail.unit if detail else None,
        "n_probes": result.n_probes,
        "n_failed_probes": result.n_failed_probes,
        # Legacy columns for the current scripts, remove once they are migrated
        "capacity_mw": result.relative_capacity_mw,
        "base_violation": baseline.status == "violated",
        "limit_kind": rejection_kind or result.search_status,
    }


def run_capacity(
    net,
    profiles: dict,
    bus: int,
    config: Mapping,
    get_baseline: Callable[[int], NetState] | None = None,
) -> pd.DataFrame:
    """Return one row per time step and direction for one connection bus.

    The time steps are taken from the profile index. The net is modified,
    so load a fresh one for every connection bus. get_baseline supplies the
    solved base case of a step, for example from a cache. Without it, every
    base case is solved here. Missing values mean that there is no such
    result, they must not be read as 0 MW.
    """
    connection = add_connection(net, bus)
    cos_phi = float(config["capacity"]["cos_phi"])
    steps = next(iter(profiles.values())).index

    rows = []
    for step in steps:
        apply_time_step(net, profiles, step)
        set_connection_power(net, connection, "import", 0.0, cos_phi)
        state = solve_state(net) if get_baseline is None else get_baseline(step)
        baseline = classify_baseline(state, config["limits"])
        for direction in DIRECTIONS:
            result = find_capacity(net, connection, direction, state, config)
            identity = {"bus": bus, "step": step, "direction": direction}
            rows.append(
                identity | _build_row(result, baseline, state, config["limits"])
            )

    types = dict.fromkeys(_FLOAT_COLUMNS, "float64")
    types |= dict.fromkeys(_STRING_COLUMNS, "string")
    types |= dict.fromkeys(_INTEGER_COLUMNS, "Int64")
    return pd.DataFrame(rows).astype(types)
