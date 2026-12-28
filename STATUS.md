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
- Phase 2a, package 3b: `baseline.py` provides a
  read-only in-memory base case cache bound to one `baseline_id`.
- Phase 2a, package 4: `runner.py` and
  `run_capacity.py` use manifest and cache, one directory per run.
- Phase 2a, package 5 (local verification pending): `analysis.py` checks a run
  for consistency and evaluates all status groups and both directions.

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
- The full violation list is available in `LimitCheck.violations`, but it is
  not written to the result files yet.
- `describe_limit` in `capacity.py` duplicates logic of `find_violations`.
- The check scope includes the high-voltage bus, checked against MV limits
  (restriction decided, not implemented).
- Add `baseline.py` to `BASELINE_SOURCES` before the cache is persisted.
- `scenario_id` is not part of the results yet.
- Old result files directly in `results/` are format 1 and no longer read.
- SimBench time stamps are local time with daylight saving (gap on 27.03.2016,
  repeated hour on 30.10.2016). Use `step` as key and never derive the time of
  day from `step % 96`; `calendar.py` has to handle this (phase 3).
- Legacy columns `capacity_mw`, `base_violation`, `limit_kind` to be removed
  after the scripts are migrated (packages 4 and 5).

## Next
- Phase 2a, package 6: check of the band assumption (power raster per bus and
  direction, counter checks).
