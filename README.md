# Netzspielraum

Time-resolved free connection capacity in medium-voltage grids: derive and
substantiate flexible connection agreement (FCA) rules.

**Guiding question:** How much additional active power (import or export) can a
connection point in a medium-voltage grid take in every quarter hour of a year,
which simple FCA rule follows from that, and what limits it?

> **Learning project and proof of concept.** It runs on a synthetic benchmark
> grid. The results are not a connection commitment and have not been validated
> against a real grid.

## Status

| Phase | Content | State |
|---|---|---|
| 0 | Setup, smoke test | done locally, CI not set up yet |
| 1 | Limit check on a two-bus network | done |
| 2 | Capacity search for one week | implemented, full-week run and review pending |
| 3 | Full year, caching, speed-up | open |
| 4 | FCA rules and backtest | open |
| 5 | Evidence manifest and report | open |
| 6 | Streamlit demo | open |

## Setup

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/smoke.py
```

## Usage

Run all commands from the repository root.

```bash
uv run pytest                              # tests
uv run ruff check                          # linting
uv run python scripts/base_week.py         # violations without a new plant
uv run python scripts/run_capacity.py      # free capacity per bus
uv run python scripts/analyze_capacity.py  # limiting elements in the results
uv run python scripts/benchmark_solver.py  # runtime of one limit check
```

`run_capacity.py` writes one Parquet file per connection bus to `results/`.

| Column | Meaning |
|---|---|
| `bus`, `step`, `direction` | connection bus, time step, `import` or `export` |
| `capacity_mw` | largest admissible additional power |
| `base_violation` | grid already violates a limit without the new plant |
| `limit_kind` | what limits, or `search_limit` / `no_baseline` |
| `limit_element_type`, `limit_element_index`, `limit_value` | limiting element |

`search_limit` means that even `p_max_mw` was admissible, so the true capacity
is unknown.

## Configuration

All settings are in `config/demo.yaml`.

| Section | Content |
|---|---|
| `grid_code` | SimBench grid, currently `1-MV-rural--0-sw` |
| `window` | first time step and number of steps (96 per day) |
| `limits` | voltage band, maximum loading, worsening tolerances |
| `capacity` | connection buses, cos phi, search range and accuracy |

## Method

For every connection bus, quarter hour and direction:

1. Solve the grid without the new plant (baseline).
2. Bisect on the additional power and solve a power flow for every trial.
3. A power is admissible if no element newly violates a limit and no existing
   violation gets worse than the tolerance.
4. Store the largest admissible power and the element violated at the smallest
   inadmissible trial.

All bus voltages, line loadings and transformer loadings are checked. Power
flows without a result are never treated as admissible.

The bisection assumes that all powers below an admissible power are admissible,
too.

## Assumptions and limitations

- Normal switching state only, no (n-1) contingency analysis.
- External grid fixed at 1.025 pu, transformer taps fixed.
- Existing generators without reactive power (cos phi 1.0).
- Voltage limits 0.965 to 1.055 pu are taken from the SimBench MV buses. They
  are not the planning criteria of a real grid operator.
- No short-circuit, protection or rapid voltage change checks.
- No limits of the upstream high-voltage grid.
- The calculation knows the time series. It is not a forecast.

## Findings so far

Week starting 2016-01-11, without a new plant:

- 34 of 672 time steps exceed 1.055 pu, at buses 14 and 15 (max. 1.0597 pu).
- The result depends on the assumptions. Measured against a limit of 1.05 pu,
  either a slack voltage of 1.015 pu or underexcited generators (cos phi 0.95)
  removed all exceedances in this week.

## Performance

One limit check takes about 58 ms on the development machine. One connection
bus takes about 45 s per 50 time steps, which extrapolates to roughly 9 hours
for a full year (35,136 steps). The target is below 15 minutes. Evaluating
[power-grid-model](https://github.com/PowerGridModel/power-grid-model) is the
next step.

## Project layout

```text
config/demo.yaml            settings
src/netzspielraum/
  grid.py                   config, SimBench grid and time series
  solver.py                 power flow, limit check, baseline comparison
  capacity.py               capacity search
scripts/                    smoke test, analyses, runs
tests/                      pytest
tools/context.py            bundle the project state into context.txt
```

## Data

Grid and time series come from [SimBench](https://simbench.de/en/), published
under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
Check its share-alike obligations before commercial use or before passing on
derived databases.
