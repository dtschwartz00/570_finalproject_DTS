"""
Closed-loop AUV homing simulation: ping -> bearing -> EKF -> replan -> execute.

Evaluated Planners:
    "pursuit"   Direct bearing pursuit; steers straight toward the estimated dock, ignoring current
                (baseline following Single 2026)
    "flow"      Time-dependent A* optimizing travel time alone (lam = 0)
    "info"      Time-dependent A* balancing travel time against bearing information gain (this work)

Modeling Assumptions (for paper methodology):
    - 2D kinematic vehicle moving at constant thrust speed through the water
    - Planner has perfect knowledge of the ambient time-varying current field
    - Own-ship navigation position is exact; uncertainty lies strictly in the dock coordinates
    - Hydrophone array provides 360-degree bearing measurements with SNR-dependent errors
      sampled from the DSP error model
"""

import math
from dataclasses import dataclass, field as dc_field

import numpy as np

from planning.ekf import BearingEKF


@dataclass
class Config:
    """Simulation hyperparameters, vehicle specs, and planner tuning constants."""
    planner: str = "info"  # Planner mode: "pursuit", "flow", or "info"
    speed: float = 1.5  # Constant through-water speed (m/s)
    start: tuple = (500.0, 1500.0)
    dock_true: tuple = (2000.0, 1500.0)
    prior_sigma: float = 200.0  # Initial 1-sigma dock position uncertainty per axis (m)
    goal_radius: float = 100.0  # Capture radius for terminal docking handoff (m)
    ping_interval: float = 2.0  # Acoustic ping period (s)
    replan_interval: float = 60.0  # Receding-horizon replanning period (s)
    snr_1km_db: float = 5.0  # Reference in-band SNR at 1 km range (dB)
    lam0: float = 2.0  # Maximum information-gain penalty weight at high uncertainty
    sigma_target: float = 10.0  # Uncertainty threshold (m) where information weight tapers to 0
    success_error: float = 15.0  # Maximum allowable dock position error at handoff (m)
    t_max: float = 5400.0  # Mission timeout (s)
    grid_cell: float = 100.0  # Spatial A* grid resolution (m)
    time_bin: float = 30.0  # Temporal discretization bin width for A* (s)


@dataclass
class Result:
    """Container for trial metrics, timing stats, and optional state histories."""
    success: bool
    reached: bool
    time: float
    final_error: float
    final_sigma: float
    n_replans: int
    plan_time_s: float
    trajectory: list = dc_field(
        default_factory=list)  # (x, y, t) vehicle states
    estimates: list = dc_field(
        default_factory=list)  # (t, xd, yd, sqrt(trace P)) EKF states


def info_weight(cfg, P):
    """
    Schedule information weight lambda from current dock uncertainty s = sqrt(trace(P)).

    Holds full weight lam0 while s >= 2 * sigma_target, then tapers linearly to 0 at s = sigma_target.
    Sustaining full weight until uncertainty nears the target prevents premature convergence cutoff
    (linear scaling from the prior drops lambda near zero around s ~ 20 m, stalling range observability).
    """
    s = math.sqrt(np.trace(P))
    return cfg.lam0 * min(1.0,
                          max(0.0, (s - cfg.sigma_target) / cfg.sigma_target))


def run(cfg, current, error_model, rng, keep_trajectory=False):
    """Execute one closed-loop homing trial and return performance metrics."""
    import time as _time

    # Initialize ground-truth dock, noisy prior estimate, EKF, and planning grid
    dock = np.array(cfg.dock_true, dtype=float)
    d0 = dock + rng.normal(0.0, cfg.prior_sigma, 2)
    ekf = BearingEKF(d0, np.eye(2) * cfg.prior_sigma**2)
    grid = Grid(3000.0, cfg.grid_cell)

    pos = np.array(cfg.start, dtype=float)
    t = 0.0
    next_ping = 0.0
    traj = [(pos[0], pos[1], t)]
    ests = [(t, ekf.d[0], ekf.d[1], math.sqrt(np.trace(ekf.P)))]
    n_replans, plan_time = 0, 0.0
    reached = False

    def ping(p, now):
        """Simulate acoustic ping at position p, sample noisy bearing, and fuse into EKF."""
        r = float(np.linalg.norm(dock - p))
        true_b = math.atan2(dock[1] - p[1], dock[0] - p[0])
        beta, rms = error_model.sample_bearing(true_b, r, cfg.snr_1km_db, rng)
        ekf.update(p, beta, rms)
        if keep_trajectory:
            ests.append((now, ekf.d[0], ekf.d[1], math.sqrt(np.trace(ekf.P))))

    def at_goal(p):
        """Check if vehicle has entered the estimated capture radius."""
        return np.linalg.norm(ekf.d - p) <= cfg.goal_radius

    while t < cfg.t_max and not reached:
        if cfg.planner == "pursuit":
            # Direct pursuit: point heading straight at estimated dock without current compensation
            dx, dy = ekf.d - pos
            h = math.atan2(dy, dx)
            wu, wv = current.velocity(pos[0], pos[1], t)
            dt = cfg.ping_interval
            pos = pos + dt * np.array(
                [cfg.speed * math.cos(h) + wu, cfg.speed * math.sin(h) + wv])
            pos = np.clip(pos, 0.0, 3000.0)
            t += dt
            ping(pos, t)
            if keep_trajectory:
                traj.append((pos[0], pos[1], t))
            reached = at_goal(pos)
            continue

        # Receding-horizon A* planners ("flow" and "info"): freeze EKF state and compute path
        v_max, _ = ekf.most_uncertain_direction()
        w = np.linalg.eigvalsh(ekf.P)
        if w[-1] < 1.2 * w[0]:
            # When covariance is nearly isotropic (e.g., initial prior), eigenvectors are arbitrary.
            # Default principal uncertainty to the line-of-sight vector (range), since bearings only
            # constrain cross-range directly.
            los = ekf.d - pos
            v_max = los / max(np.linalg.norm(los), 1e-9)

        lam = info_weight(cfg, ekf.P) if cfg.planner == "info" else 0.0
        t0 = _time.perf_counter()
        path, _ = plan(grid,
                       current,
                       cfg.speed,
                       tuple(pos),
                       t,
                       tuple(ekf.d),
                       cfg.goal_radius,
                       lam=lam,
                       v_max=tuple(v_max),
                       time_bin=cfg.time_bin,
                       horizon=cfg.t_max - t + 600.0)
        plan_time += _time.perf_counter() - t0
        n_replans += 1

        if path is None or len(path) < 2:
            # Fallback when already inside/adjacent to goal cell or no grid path is found:
            # command a straight segment to a point 10% inside the estimated capture circle.
            to_est = ekf.d - pos
            dist = float(np.linalg.norm(to_est))
            target = ekf.d - to_est / max(dist, 1e-9) * 0.9 * cfg.goal_radius
            path = [(pos[0], pos[1], t), (target[0], target[1], t)]

        # Anchor path start to exact continuous vehicle position and execute up to replan_interval
        path[0] = (pos[0], pos[1], t)
        t_stop = t + cfg.replan_interval
        for (x0, y0, ta), (x1, y1, tb) in zip(path[:-1], path[1:]):
            seg_t0 = t
            length = math.hypot(x1 - x0, y1 - y0)
            if length < 1e-6:
                continue
            ex, ey = (x1 - x0) / length, (y1 - y0) / length

            # Step along edge in ping-interval increments using exact instantaneous currents
            done = 0.0
            while done < length - 1e-6:
                wu, wv = current.velocity(pos[0], pos[1], t)
                s = ground_speed_along(ex, ey, wu, wv, cfg.speed)
                if s is None:
                    s = 0.05  # Fallback creep speed if current overpowers AUV
                to_ping = max(next_ping + cfg.ping_interval - t, 1e-3)
                dt = min(to_ping, (length - done) / s)
                step = min(s * dt, length - done)
                pos = pos + step * np.array([ex, ey])
                done += step
                t += dt
                if t >= next_ping + cfg.ping_interval - 1e-9:
                    next_ping = t
                    ping(pos, t)
                    if keep_trajectory:
                        traj.append((pos[0], pos[1], t))
                    if at_goal(pos):
                        reached = True
                        break
                    if t >= t_stop:
                        break  # Trigger replanning timer mid-segment if needed
            if reached or t >= t_stop:
                break
        if keep_trajectory:
            traj.append((pos[0], pos[1], t))
        if not reached:
            reached = at_goal(pos)

    err = float(np.linalg.norm(ekf.d - dock))
    return Result(success=reached and err <= cfg.success_error,
                  reached=reached,
                  time=t,
                  final_error=err,
                  final_sigma=math.sqrt(np.trace(ekf.P)),
                  n_replans=n_replans,
                  plan_time_s=plan_time,
                  trajectory=traj if keep_trajectory else [],
                  estimates=ests if keep_trajectory else [])
