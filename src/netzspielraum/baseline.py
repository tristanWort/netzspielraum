"""Solve each base case once and share it between connection points.

The cache keeps physical states only. Limits are applied by the caller, so
they can change without solving again. Nothing is stored on disk.
"""

import copy
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

import pandas as pd

from netzspielraum.grid import apply_time_step
from netzspielraum.manifest import compute_baseline_identity
from netzspielraum.solver import NetState, solve_state


def freeze_state(state: NetState) -> NetState:
    """Return a read-only copy of a state."""
    return replace(
        state,
        u_pu=MappingProxyType(dict(state.u_pu)),
        loading_percent=MappingProxyType(dict(state.loading_percent)),
        vn_kv=MappingProxyType(dict(state.vn_kv)),
    )


class BaselineCache:
    """Base cases of one baseline_id, keyed by time step.

    Pass the net without the new plant and the unsliced profiles. Both are
    copied, so later changes by the caller have no effect.
    """

    def __init__(self, net, profiles: Mapping, time_axis: pd.Series) -> None:
        self._net = copy.deepcopy(net)
        self._profiles = {key: frame.copy() for key, frame in profiles.items()}
        self._steps = time_axis.index
        identity = compute_baseline_identity(self._net, self._profiles, time_axis)
        self._baseline_id = identity.baseline_id
        self._states: dict[int, NetState] = {}

    @property
    def baseline_id(self) -> str:
        return self._baseline_id

    @property
    def n_solved(self) -> int:
        """Number of base case power flows, including failed ones."""
        return len(self._states)

    def get(self, step: int, baseline_id: str) -> NetState:
        """Return the base case of a time step and solve it on first use.

        baseline_id is the identity the caller expects. A failed base case is
        cached too and keeps its failure.
        """
        if baseline_id != self._baseline_id:
            raise ValueError(
                f"Cache holds baseline {self._baseline_id[:12]}, "
                f"requested {baseline_id[:12]}"
            )
        if step not in self._states:
            if step not in self._steps:
                raise KeyError(f"Unknown time step: {step}")
            apply_time_step(self._net, self._profiles, step)
            self._states[step] = freeze_state(solve_state(self._net))
        return self._states[step]
