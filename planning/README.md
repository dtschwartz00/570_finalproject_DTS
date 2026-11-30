# Planner and simulation: design notes

Everything the method section of the paper needs, in one place.

## Pipeline

```
ping (every 2 s) -> noisy bearing (DSP error model) -> EKF update of the dock estimate
     -> every 60 s: freeze the EKF state, plan with time-dependent A*, follow the plan
     -> stop when within 100 m of the estimated dock (handoff to terminal docking)
```

## Files

| File | What it does |
| --- | --- |
| `planning/currents.py` | Analytic current fields: none, uniform cross-current, reversing tide (1800 s period, random phase) |
| `planning/kinematics.py` | Constant speed through the water + current; ground speed along an edge (vehicle crabs into cross-currents) |
| `planning/ekf.py` | Bearing-only EKF for the dock position, with 3-sigma innovation gating to reject outlier bearings |
| `planning/td_astar.py` | Time-dependent A* on a space-time grid, with the information term |
| `sim/error_model.py` | Turns range into SNR (spherical spreading + 8 dB/km absorption) and draws bearings from the DSP error model |
| `sim/homing.py` | Closed-loop simulation and the three planners |
| `notebooks/run_experiments.py` | All experiments and figures |

## Key design decisions (and why)

**Search space.** States are (cell, time bin): 100 m cells, 30 s bins, 8-connected moves.
Edge durations use the current at the edge midpoint at departure time. Because time is part of the
state, the search is over a true space-time graph, so no FIFO assumption or waiting action is needed.
States in the same time bin are merged (keeping the cheapest), an approximation that bounds the graph
size. A 50 m / 15 s grid gave path costs within 1% but was about 17x slower.

**Edge cost.** `c = dt * (1 + lam * (1 - g))` with

```
g = (v . u_perp)^2 + (v . u_los)^2 * (e . u_perp)^2
```

`v` = most uncertain direction of the dock estimate, `u_los` = line of sight from the edge midpoint to
the estimated dock, `u_perp` = perpendicular to it, `e` = edge direction. A bearing only informs the dock
position along `u_perp`. If the worst uncertainty is across the line of sight, any bearing helps (first
term). If it is along the line of sight (range, the usual case), information comes from the bearing
*changing*, i.e. from moving across the line of sight (second term). Driving straight in gives `g = 0`.

An earlier version used only the first term, which scores *positions* rather than *motion*. It never
detoured, because only positions ~90 deg around the dock score well. The parallax term fixed this.

**Why A* is valid (the instructor's question).** `v`, `lam` and the dock estimate come from the EKF at
the start of each search and are held fixed during it. Each edge cost then depends only on the edge and
its departure time, so path cost is a sum of edge costs. The uncertainty is updated between searches
(receding horizon). Limitation: a single plan is myopic, it does not anticipate how its own future
bearings will shrink the uncertainty. Exact treatment needs belief-space planning (state includes P).

**Admissible heuristic.** `max(0, distance to estimate - 100 m) / (speed + peak current)`. Every edge
costs at least its duration (the penalty is >= 0) and nothing moves faster than speed + peak current.

**Information weight schedule.** `lam = lam0 * clip((s - s_t) / s_t, 0, 1)`, with `s = sqrt(trace P)`,
`s_t = 10 m`, `lam0 = 2`. Full weight until the estimate is within 2 s_t, then off at s_t. An earlier
schedule shrank the weight in proportion to s from the prior; it was ~0 by s = 20 m, so the planner
stopped gathering information just before it would have succeeded.

**First plan.** The prior covariance is isotropic, so its eigenvector is arbitrary. When the eigenvalues
are within 20%, the line of sight is used as `v` (bearings never inform range directly).

## Assumptions to state in the paper

- 2D, kinematic vehicle at 1.5 m/s through the water; no dynamics or turning limits.
- The planner knows the current field exactly (perfect forecast).
- The vehicle knows its own position in its navigation frame; the unknown is the dock position.
- The hydrophone array gives a 360 deg bearing (3+ elements); error statistics from the DSP pipeline.
- Prior dock error: Gaussian, 200 m per axis. Start 1500 m from the dock.
- Success: dock estimate within 15 m of the truth at handoff (100 m from the estimate).

## Baselines

- **Direct pursuit**: points at the estimated dock every ping, ignoring the current.
- **Flow-aware A\***: same planner with `lam = 0` (time-optimal homing to the estimate).
