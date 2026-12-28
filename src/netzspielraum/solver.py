"""Run a power flow and check the results against limits."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandapower as pp
from pandapower.powerflow import LoadflowNotConverged

# Check scope: all in-service buses (every voltage level) and these branch types
BRANCH_TYPES = ("line", "trafo", "trafo3w")
# Branch types without a loading check. A grid using them is rejected.
UNCHECKED_BRANCH_TYPES = ("impedance",)


@dataclass(frozen=True)
class Violation:
    """One element outside its limit. value, threshold and base_value use unit.

    base_value and tolerance refer to the base case and are None without one.
    tolerance is set only if the element already violated the same limit there.
    severity is the excess beyond the allowance relative to the limit band.
    """

    element_type: str
    element_index: int
    kind: str
    value: float
    threshold: float
    unit: str
    severity: float
    base_value: float | None = None
    tolerance: float | None = None

    @property
    def admissible(self) -> bool:
        """True for a pre-existing violation that did not get worse."""
        return self.severity <= 0


@dataclass(frozen=True)
class LimitCheck:
    """Result of a limit check.

    element_type/element_index identify the element that uses the largest share
    of its limit, even if the state is allowed.
    kind: "undervoltage", "overvoltage", "overload", "no_result", "not_converged",
    and from check_against_baseline also "ok" and "no_baseline".
    value: u_pu for voltage, loading_percent for loading, otherwise None.
    violations lists every element outside its limit, including tolerated ones.
    """

    allowed: bool
    element_type: str | None
    element_index: int | None
    kind: str
    value: float | None
    violations: tuple[Violation, ...] = ()


@dataclass(frozen=True)
class NetState:
    """Solved grid state. failure is set if there is no usable result."""

    u_pu: dict[int, float]
    loading_percent: dict[tuple[str, int], float]
    failure: LimitCheck | None = None


def _no_result(element_type: str | None, index: int | None) -> NetState:
    failure = LimitCheck(False, element_type, index, "no_result", None)
    return NetState({}, {}, failure)


def solve_state(net) -> NetState:
    """Run the power flow and copy voltages and loadings out of the net."""
    for element_type in UNCHECKED_BRANCH_TYPES:
        table = net.get(element_type)
        if table is not None and not table.empty and table.in_service.any():
            raise ValueError(f"No limit check for element type {element_type}")

    try:
        pp.runpp(net)
    except LoadflowNotConverged:
        return NetState({}, {}, LimitCheck(False, None, None, "not_converged", None))

    u_pu = {}
    for index in net.bus.index[net.bus.in_service]:
        value = float(net.res_bus.at[index, "vm_pu"])
        if not math.isfinite(value):  # e.g. unsupplied bus
            return _no_result("bus", int(index))
        u_pu[int(index)] = value

    loading_percent = {}
    for element_type in BRANCH_TYPES:
        table = net[element_type]
        if table.empty:
            continue
        results = net[f"res_{element_type}"]
        for index in table.index[table.in_service]:
            value = float(results.at[index, "loading_percent"])
            if not math.isfinite(value):
                return _no_result(element_type, int(index))
            loading_percent[(element_type, int(index))] = value

    return NetState(u_pu, loading_percent)


def describe_scope(net) -> dict:
    """Count the checked elements. Buses are grouped by nominal voltage in kV."""
    buses = net.bus[net.bus.in_service]
    scope = {
        "bus": {
            float(vn_kv): int(count)
            for vn_kv, count in buses.vn_kv.value_counts().items()
        }
    }
    for element_type in BRANCH_TYPES:
        table = net[element_type]
        scope[element_type] = 0 if table.empty else int(table.in_service.sum())
    return scope


def _read_limits(config: Mapping[str, float]) -> tuple[float, float, float]:
    u_min_pu = float(config["u_min_pu"])
    u_max_pu = float(config["u_max_pu"])
    max_loading_percent = float(config["max_loading_percent"])
    if not all(map(math.isfinite, (u_min_pu, u_max_pu, max_loading_percent))):
        raise ValueError("Limits must be finite")
    if not u_min_pu < 1.0 < u_max_pu:
        raise ValueError("Expected: u_min_pu < 1.0 < u_max_pu")
    if not max_loading_percent > 0:
        raise ValueError("max_loading_percent must be positive")
    return u_min_pu, u_max_pu, max_loading_percent


def _read_tolerances(config: Mapping[str, float]) -> tuple[float, float]:
    tolerance_u_pu = float(config["worsening_tolerance_u_pu"])
    tolerance_percent = float(config["worsening_tolerance_loading_percent"])
    for tolerance in (tolerance_u_pu, tolerance_percent):
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Tolerances must be finite and not negative")
    return tolerance_u_pu, tolerance_percent


def _exceedances(state: NetState, config: Mapping[str, float]) -> dict:
    """Return {(type, index, kind): (excess, limit band, value, threshold)}."""
    u_min_pu, u_max_pu, max_loading_percent = _read_limits(config)
    found = {}
    for index, u_pu in state.u_pu.items():
        if u_pu > u_max_pu:
            entry = (u_pu - u_max_pu, u_max_pu - 1.0, u_pu, u_max_pu)
            found[("bus", index, "overvoltage")] = entry
        elif u_pu < u_min_pu:
            entry = (u_min_pu - u_pu, 1.0 - u_min_pu, u_pu, u_min_pu)
            found[("bus", index, "undervoltage")] = entry
    for (element_type, index), percent in state.loading_percent.items():
        if percent > max_loading_percent:
            excess = percent - max_loading_percent
            entry = (excess, max_loading_percent, percent, max_loading_percent)
            found[(element_type, index, "overload")] = entry
    return found


def find_violations(
    state: NetState,
    config: Mapping[str, float],
    baseline: NetState | None = None,
) -> tuple[Violation, ...]:
    """List every violation of a solved state, buses first.

    With a baseline, violations that already existed there are compared with
    it, using the worsening tolerances from config. Without a baseline, or if
    the violation is new, nothing is tolerated.
    """
    for checked in (state, baseline):
        if checked is not None and checked.failure is not None:
            raise ValueError("A state without result has no violation list")

    existing = {}
    if baseline is not None:
        tolerance_u_pu, tolerance_percent = _read_tolerances(config)
        existing = _exceedances(baseline, config)

    violations = []
    for key, (excess, band, value, threshold) in _exceedances(state, config).items():
        element_type, index, kind = key
        is_load = kind == "overload"

        base_value = None
        if baseline is not None:
            if is_load:
                base_value = baseline.loading_percent.get((element_type, index))
            else:
                base_value = baseline.u_pu.get(index)

        tolerance, allowance = None, 0.0
        if key in existing:
            tolerance = tolerance_percent if is_load else tolerance_u_pu
            allowance = existing[key][0] + tolerance

        violations.append(
            Violation(
                element_type,
                index,
                kind,
                value,
                threshold,
                "loading_percent" if is_load else "u_pu",
                (excess - allowance) / band,
                base_value,
                tolerance,
            )
        )
    return tuple(violations)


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

    if not candidates:
        return LimitCheck(False, None, None, "no_result", None)

    _, element_type, element_index, kind, value = max(
        candidates, key=lambda candidate: candidate[0]
    )
    violations = find_violations(state, config)
    return LimitCheck(
        not violations, element_type, element_index, kind, value, violations
    )


def check_limits(net, config: Mapping[str, float]) -> LimitCheck:
    """Run the power flow and check voltage band and loading."""
    _read_limits(config)  # fail on a bad config before solving
    return check_state(solve_state(net), config)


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
    _read_tolerances(config)
    _read_limits(config)

    if baseline.failure is not None:
        return LimitCheck(False, None, None, "no_baseline", None)
    state = solve_state(net)
    if state.failure is not None:
        return state.failure
    if not state.u_pu and not state.loading_percent:
        return LimitCheck(False, None, None, "no_result", None)

    violations = find_violations(state, config, baseline)
    rejected = [violation for violation in violations if not violation.admissible]
    if not rejected:
        return LimitCheck(True, None, None, "ok", None, violations)

    worst = max(rejected, key=lambda violation: violation.severity)
    return LimitCheck(
        False,
        worst.element_type,
        worst.element_index,
        worst.kind,
        worst.value,
        violations,
    )
