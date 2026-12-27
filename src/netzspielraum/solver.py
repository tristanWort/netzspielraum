"""Run a power flow and check the results against limits."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandapower as pp
from pandapower.powerflow import LoadflowNotConverged


@dataclass(frozen=True)
class LimitCheck:
    """Result of a limit check.

    element_type/element_index identify the element that uses the largest share
    of its limit, even if the state is allowed.
    kind: "undervoltage", "overvoltage", "overload", "no_result", "not_converged",
    and from check_against_baseline also "ok" and "no_baseline".
    value: u_pu for voltage, loading_percent for loading, otherwise None.
    """

    allowed: bool
    element_type: str | None
    element_index: int | None
    kind: str
    value: float | None


@dataclass(frozen=True)
class NetState:
    """Solved grid state. failure is set if there is no usable result."""

    u_pu: dict[int, float]
    loading_percent: dict[tuple[str, int], float]
    failure: LimitCheck | None = None


def solve_state(net) -> NetState:
    """Run the power flow and copy voltages and loadings out of the net."""
    try:
        pp.runpp(net)
    except LoadflowNotConverged:
        return NetState({}, {}, LimitCheck(False, None, None, "not_converged", None))

    u_pu = {}
    for index in net.bus.index[net.bus.in_service]:
        value = float(net.res_bus.at[index, "vm_pu"])
        if math.isnan(value):  # e.g. unsupplied bus
            failure = LimitCheck(False, "bus", int(index), "no_result", None)
            return NetState({}, {}, failure)
        u_pu[int(index)] = value

    loading_percent = {}
    for element_type in ("line", "trafo", "trafo3w"):
        table = net[element_type]
        if table.empty:
            continue
        results = net[f"res_{element_type}"]
        for index in table.index[table.in_service]:
            value = float(results.at[index, "loading_percent"])
            if math.isnan(value):
                failure = LimitCheck(False, element_type, int(index), "no_result", None)
                return NetState({}, {}, failure)
            loading_percent[(element_type, int(index))] = value

    return NetState(u_pu, loading_percent)


def _read_limits(config: Mapping[str, float]) -> tuple[float, float, float]:
    u_min_pu = float(config["u_min_pu"])
    u_max_pu = float(config["u_max_pu"])
    max_loading_percent = float(config["max_loading_percent"])
    if not u_min_pu < 1.0 < u_max_pu:
        raise ValueError("Expected: u_min_pu < 1.0 < u_max_pu")
    if not max_loading_percent > 0:
        raise ValueError("max_loading_percent must be positive")
    return u_min_pu, u_max_pu, max_loading_percent


def check_state(state: NetState, config: Mapping[str, float]) -> LimitCheck:
    """Check a solved state against voltage band and loading limit.

    config requires u_min_pu, u_max_pu and max_loading_percent.
    There are intentionally no default values.
    """
    u_min_pu, u_max_pu, max_loading_percent = _read_limits(config)
    if state.failure is not None:
        return state.failure

    # Candidate: (utilisation, type, index, kind, value). Utilisation > 1 = violated.
    candidates = []
    for index, u_pu in state.u_pu.items():
        under = (1.0 - u_pu) / (1.0 - u_min_pu)
        over = (u_pu - 1.0) / (u_max_pu - 1.0)
        if over > under:
            candidates.append((over, "bus", index, "overvoltage", u_pu))
        else:
            candidates.append((under, "bus", index, "undervoltage", u_pu))

    for (element_type, index), percent in state.loading_percent.items():
        utilisation = percent / max_loading_percent
        candidates.append((utilisation, element_type, index, "overload", percent))

    utilisation, element_type, element_index, kind, value = max(
        candidates, key=lambda candidate: candidate[0]
    )
    return LimitCheck(utilisation <= 1.0, element_type, element_index, kind, value)


def check_limits(net, config: Mapping[str, float]) -> LimitCheck:
    """Run the power flow and check voltage band and loading."""
    _read_limits(config)  # fail on a bad config before solving
    return check_state(solve_state(net), config)


def _find_violations(state: NetState, config: Mapping[str, float]) -> dict:
    """Return {(type, index, kind): (excess, limit band, value)}."""
    u_min_pu, u_max_pu, max_loading_percent = _read_limits(config)
    violations = {}
    for index, u_pu in state.u_pu.items():
        if u_pu > u_max_pu:
            entry = (u_pu - u_max_pu, u_max_pu - 1.0, u_pu)
            violations[("bus", index, "overvoltage")] = entry
        elif u_pu < u_min_pu:
            entry = (u_min_pu - u_pu, 1.0 - u_min_pu, u_pu)
            violations[("bus", index, "undervoltage")] = entry
    for (element_type, index), percent in state.loading_percent.items():
        if percent > max_loading_percent:
            entry = (percent - max_loading_percent, max_loading_percent, percent)
            violations[(element_type, index, "overload")] = entry
    return violations


def check_against_baseline(
    net, baseline: NetState, config: Mapping[str, float]
) -> LimitCheck:
    """Solve the net and compare it with the state without the new plant.

    Elements within limits in the baseline must stay within limits. Elements
    already violating must not get worse by more than the tolerance.
    config additionally requires worsening_tolerance_u_pu and
    worsening_tolerance_loading_percent.

    If not allowed, the element with the largest inadmissible excess relative
    to its limit band is reported.
    """
    tolerance_u_pu = float(config["worsening_tolerance_u_pu"])
    tolerance_percent = float(config["worsening_tolerance_loading_percent"])
    if tolerance_u_pu < 0 or tolerance_percent < 0:
        raise ValueError("Tolerances must not be negative")
    _read_limits(config)

    if baseline.failure is not None:
        return LimitCheck(False, None, None, "no_baseline", None)
    state = solve_state(net)
    if state.failure is not None:
        return state.failure

    existing = _find_violations(baseline, config)
    worst = None
    for key, (excess, band, value) in _find_violations(state, config).items():
        element_type, element_index, kind = key
        allowance = 0.0
        if key in existing:
            tolerance = tolerance_percent if kind == "overload" else tolerance_u_pu
            allowance = existing[key][0] + tolerance
        severity = (excess - allowance) / band
        if severity > 0 and (worst is None or severity > worst[0]):
            worst = (severity, element_type, element_index, kind, value)

    if worst is None:
        return LimitCheck(True, None, None, "ok", None)
    return LimitCheck(False, *worst[1:])
