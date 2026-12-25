"""Run a power flow and check the results against limits."""

from collections.abc import Mapping
from dataclasses import dataclass

import pandapower as pp
from pandapower.powerflow import LoadflowNotConverged


@dataclass(frozen=True)
class LimitCheck:
    """Result of a limit check.

    element_type/element_index identify the element that uses the largest share
    of its limit, even if the state is allowed.
    kind: "undervoltage", "overvoltage", "overload", "no_result", "not_converged".
    value: u_pu for voltage, loading_percent for loading, otherwise None.
    """

    allowed: bool
    element_type: str | None
    element_index: int | None
    kind: str
    value: float | None


def check_limits(net, config: Mapping[str, float]) -> LimitCheck:
    """Run the power flow and check voltage band and loading.

    config requires u_min_pu, u_max_pu and max_loading_percent.
    There are intentionally no default values.
    """
    u_min_pu = float(config["u_min_pu"])
    u_max_pu = float(config["u_max_pu"])
    max_loading_percent = float(config["max_loading_percent"])
    if not u_min_pu < 1.0 < u_max_pu:
        raise ValueError("Expected: u_min_pu < 1.0 < u_max_pu")
    if not max_loading_percent > 0:
        raise ValueError("max_loading_percent must be positive")

    try:
        pp.runpp(net)
    except LoadflowNotConverged:
        return LimitCheck(False, None, None, "not_converged", None)

    # Candidate: (utilisation, type, index, kind, value). Utilisation > 1 = violated.
    candidates = []

    for index in net.bus.index[net.bus.in_service]:
        u_pu = float(net.res_bus.at[index, "vm_pu"])
        if u_pu != u_pu:  # NaN, e.g. unsupplied bus
            return LimitCheck(False, "bus", int(index), "no_result", None)
        under = (1.0 - u_pu) / (1.0 - u_min_pu)
        over = (u_pu - 1.0) / (u_max_pu - 1.0)
        if over > under:
            candidates.append((over, "bus", int(index), "overvoltage", u_pu))
        else:
            candidates.append((under, "bus", int(index), "undervoltage", u_pu))

    for element_type in ("line", "trafo", "trafo3w"):
        table = net[element_type]
        if table.empty:
            continue
        results = net[f"res_{element_type}"]
        for index in table.index[table.in_service]:
            loading_percent = float(results.at[index, "loading_percent"])
            if loading_percent != loading_percent:
                return LimitCheck(False, element_type, int(index), "no_result", None)
            candidates.append(
                (
                    loading_percent / max_loading_percent,
                    element_type,
                    int(index),
                    "overload",
                    loading_percent,
                )
            )

    utilisation, element_type, element_index, kind, value = max(
        candidates, key=lambda candidate: candidate[0]
    )
    return LimitCheck(utilisation <= 1.0, element_type, element_index, kind, value)
