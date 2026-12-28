# Status

## Done
- Phase 2a, package 1: `capacity.py` separates baseline status, search status,
  absolute capacity and relative capacity.
- Regression on the reference week: `capacity_mw` identical to the previous
  version for buses 15 and 69.
- Phase 2a, package 2: `solver.py` returns the
  full violation list, rejects non-finite limits, tolerances and results, and
  documents the check scope.
- Phase 2a, package 3: `manifest.py` provides
  `baseline_id`, `run_id`, `inputs_hash` and the effective inputs.
- Phase 2a, package 3b (local verification pending): `baseline.py` provides a
  read-only in-memory base case cache bound to one `baseline_id`.

## Decisions
- Restrict the check scope to MV buses via config, as a separate change before
  phase 2b.

## Findings (week starting 2016-01-11)
- 34 of 672 steps have a violated base case. No absolute band exists there.
- Relative export capacity in these steps, bus 15: 0 MW for tolerance factors
  0, 0.5 and 1.0.
- Relative export capacity in these steps, bus 69: mean 0 / 2.41 / 2.57 MW for
  tolerance factors 0 / 0.5 / 1.0. It depends on a non-zero tolerance.
  Diagnostic only, do not use for FCA rules.

## Open
- Gap check for the bisection (package 6).
- README column table is outdated.
- The full violation list is available in `LimitCheck.violations`, but it is
  not written to the result files yet.
- `describe_limit` in `capacity.py` duplicates logic of `find_violations`.
- The check scope includes the high-voltage bus, checked against MV limits
  (restriction decided, not implemented).
- The manifest and the cache are not used by `run_capacity.py` yet
  (package 4). `run_capacity` in `capacity.py` needs a way to take the cached
  state.
- Add `baseline.py` to `BASELINE_SOURCES` before the cache is persisted.
- `scenario_id` and `timestamp` are not part of the results yet.
- SimBench time stamps are local time with daylight saving (gap on 27.03.2016,
  repeated hour on 30.10.2016). Use `step` as key and never derive the time of
  day from `step % 96`; `calendar.py` has to handle this (phase 3).
- Legacy columns `capacity_mw`, `base_violation`, `limit_kind` to be removed
  after the scripts are migrated (packages 4 and 5).

## Next
- Phase 2a, package 4: integrate manifest and cache into
  `scripts/run_capacity.py`, no overwriting of earlier runs.
