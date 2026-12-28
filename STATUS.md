# Status

## Done
- Phase 2a, package 1: `capacity.py` separates baseline status, search status,
  absolute capacity and relative capacity.
- Regression on the reference week: `capacity_mw` identical to the previous
  version for buses 15 and 69.
- Phase 2a, package 2 (local verification pending): `solver.py` returns the
  full violation list, rejects non-finite limits, tolerances and results, and
  documents the check scope.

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
- The check scope includes the high-voltage bus, checked against MV limits.
- Legacy columns `capacity_mw`, `base_violation`, `limit_kind` to be removed
  after the scripts are migrated (packages 4 and 5).

## Next
- Phase 2a, package 3: `manifest.py`, run identity and effective inputs.
