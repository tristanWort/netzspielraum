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
- Phase 2a, package 5: `analysis.py` checks a run
  for consistency and evaluates all status groups and both directions.
- Phase 2a, package 5b: the voltage check is restricted to
  `limits.u_check_vn_kv`. `NetState` carries the nominal voltage per bus. The
  recomputed reference week shows no differences to run
  `20261228T144650Z-ebfe2370-a11a0a`.
- Phase 2a, package 6a: `gapcheck.py` and `check_band.py` probe selected cases
  of a run.
- Phase 2a, package 6b: decision recorded below. Phase 2a is complete.
- Phase 2b: `scenarios.py` with `config/scenarios.yaml`, verified locally. The
  noise tolerance of 0.001 MW is an assumption.
- Phase 2b: scenarios are wired into capacity runs. `runner.py` materializes the
  scenario before `baseline_id` and window slicing, stores it in the manifest
  under `inputs.config.scenario` and writes `flagged_sgen.csv`.
  `run_capacity.py` takes an optional scenario name.
- Regression: scenario A run `20270101T154319Z-cf253345-3c30db` shows no
  differences to run `20261228T162132Z-d41bf15d-5c368a` in the columns checked
  by `compare_runs.py` (2688 rows). 672 base case power flows, 13440 search
  power flows per bus, no failed probes, no flagged sgen values in the full
  year.
- Phase 2b: `replay.py` rebuilds configuration and effective inputs of a run
  from its manifest and rejects a differing `baseline_id`. `check_band.py` and
  `check_tolerance.py` use it. `check_tolerance.py` requires a run directory,
  stores its results and aborts if factor 1.0 does not reproduce the stored
  capacities.
- Counter checks of run `20270101T154319Z-cf253345-3c30db` accepted: tolerance
  check `20270101T162821Z-e7deae`, gap check `20270101T163333Z-3c1ecc` (107
  cases, no physical or numerical gap, all interval ends reproduced, no
  contradiction with the stored capacities).

## Decisions
- Package 6b (run `20261228T162132Z-d41bf15d-5c368a`, gap check
  `20261231T172120Z-86fc15`): keep bisection; no exclusions for the checked
  run. No physical or numerical gap was observed in 107 sampled cases on a
  0.25 MW raster. This is not a proof of monotonicity and does not establish
  the band assumption for B or C. Repeat targeted checks on relevant variants
  and with a sample spread across the full-year run; no exhaustive raster is
  planned unless findings justify broader checks.

## Phase 2b: agreed approach

| Variant | External grid voltage | Power factor of existing generators |
|---|---:|---|
| A (reference) | 1.025 p.u. | 1.00 |
| B (voltage sensitivity) | 1.015 p.u. | 1.00 |
| C (reactive power sensitivity) | 1.025 p.u. | 0.95, underexcited (absorbing reactive power) |

- Keep the grid, active-power profiles, evaluation windows, voltage-check
  scope and limits identical. B changes only the external grid voltage; C
  changes only reactive power of the selected existing generators. These are
  model sensitivities, not operating recommendations or proof of capability.
- In C, apply the same power factor to all in-service existing `sgen` elements
  with an active-power profile. Record the selected element IDs and exclude the
  new connection. For positive feed-in, `q_mvar` is negative; for zero feed-in
  it is zero. For small negative wind-profile noise, use zero active power
  only to calculate reactive power; leave the active-power profile unchanged.
  Define the noise tolerance in config and flag larger negative values.
- Materialize the scenario before computing `baseline_id` and before slicing
  the time window: set the external grid voltage in the effective net and put
  generator reactive power in the full `("sgen", "q_mvar")` profile. The old
  `sensitivity_overvoltage.py` writes reactive power after `apply_time_step()`;
  such a late change is not captured by the current baseline hash. Use the same
  effective inputs for base cases, capacity runs and counter checks. No cache
  redesign is needed (`grid.py`, `manifest.py`, `baseline.py` in `context.txt`).
- Use a readable `scenario_id`: variant name plus a short fingerprint of the
  canonical scenario assumptions. Store the complete fingerprint and effective
  assumptions in the manifest. `baseline_id` identifies the effective physical
  inputs and stays the cache key together with `step`; `run_id` identifies one
  execution. A different scenario label alone must not invalidate the cache.
- Outside the reference week, select the entire local day containing peak
  aggregate load and the entire local day containing peak aggregate generation.
  Select once from the unchanged active-power profiles and reuse the exact same
  `step` values for A, B and C. If these days miss a relevant grid stress, add a
  targeted case with strong reverse flow or low voltage headroom. These are
  diagnostic cases, not independent FCA test data.

## Findings (week starting 2016-01-11)
- 34 of 672 steps have a violated base case. No absolute band exists there.
- Relative export capacity in these steps, bus 15: 0 MW for tolerance factors
  0, 0.5 and 1.0.
- Relative export capacity in these steps, bus 69: mean 0 / 2.41 / 2.57 MW for
  tolerance factors 0 / 0.5 / 1.0. It depends on a non-zero tolerance.
  Diagnostic only, do not use for FCA rules.
- Limiting element at bus 69 in these 34 steps: at factor 0 the pre-existing
  overvoltage at bus 14 (29 steps) or 15 (5 steps); at factor 1.0 a new
  overvoltage at bus 69 (34 steps). The tolerance therefore decides whether the
  weak coupling to buses 14 and 15 blocks any export.
- Package 4 accepted: results with and without cache are equal for buses 15
  and 69.
- Bus 15 has 43 of 672 steps without demonstrated positive absolute export
  capacity: 34 with a violated base case and 9 with a clean base case but no
  positive capacity found at 0.05 MW search resolution. This does not establish
  exactly zero capacity for the 9 clean cases. Two episodes: 12.01. about
  04:00-07:00 and 16.01. 19:00 to 17.01. 05:00. None between 07:00 and 19:00.
  Two nights of one winter week do not justify a recurring time-window rule.

## Open
- The full violation list is available in `LimitCheck.violations` but is not
  written to results yet. Save it for critical base cases and counter checks,
  not for every search probe.
- `describe_limit` in `capacity.py` duplicates logic of `find_violations`.
- Add `baseline.py` to `BASELINE_SOURCES` before the cache is persisted.
- Old result files directly in `results/` are format 1 and no longer read.
- SimBench time stamps are local time with daylight saving (gap on 27.03.2016,
  repeated hour on 30.10.2016). Use `step` as key and never derive the time of
  day from `step % 96`; `calendar.py` has to handle this (phase 3).
- Legacy columns `capacity_mw`, `base_violation`, `limit_kind` to be removed
  after the scripts are migrated (packages 4 and 5).
- Runtime of the reference week (run `20270101T154319Z-cf253345-3c30db`):
  bus 15 512 s, bus 69 271 s. The difference is not explained by the base case
  solves alone; profile before speeding up (phase 3).

## Next
1. Run and report base cases for A, B and C on the same reference week and
   extreme days. Compare voltage minima and maxima, line and transformer
   loading, violation duration and severity, and failed solves. Then run the
   capacity search for A and at least one justified comparison variant at both
   buses and for both directions. Do not select the variant solely by the
   highest capacity.
