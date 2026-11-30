"""Closed-loop homing simulation: ping -> bearing -> EKF -> replan -> move.

Planners compared:
    "pursuit"     steer straight at the estimated dock, ignoring the current
                  (direct bearing pursuit, as in Single 2026)
    "flow"        time-dependent A* toward the estimated dock, no information term
    "info"        time-dependent A* with the information term (this work)

Assumptions (state them in the paper):
    - 2D, kinematic vehicle at constant speed through the water.
    - The current field is known to the planner (a perfect forecast).
    - The vehicle knows its own position in its navigation frame; the unknown
      is the dock position in that frame.
    - The hydrophone array gives a full 360 deg bearing (e.g. 3+ elements),
      with errors from the DSP error model.
"""

import math
from dataclasses import dataclass, field as dc_field

import numpy as np

from planning.ekf import BearingEKF
from planning.kinematics import ground_speed_along, heading_for_edge
from planning.td_astar import Grid, plan


@dataclass
class Config:
    planner: str = "info"            # "pursuit", "flow" or "info"
    speed: float = 1.5               # m/s through the water
    start: tuple = (500.0, 1500.0)
    dock_true: tuple = (2000.0, 1500.0)
    prior_sigma: float = 200.0       # initial dock uncertainty per axis (m)
    goal_radius: float = 100.0       # handoff to terminal docking (m)
    ping_interval: float = 2.0       # s
    replan_interval: float = 60.0    # s
    snr_1km_db: float = 5.0          # in-band SNR at 1 km range
    lam0: float = 2.0                # information weight at full uncertainty
    sigma_target: float = 10.0       # uncertainty (m) at which the weight is ~0
    success_error: float = 15.0      # handoff error below this counts as success (m)
    t_max: float = 5400.0            # give up after this long (s)
    grid_cell: float = 100.0
    time_bin: float = 30.0


@dataclass
class Result:
    success: bool
    reached: bool
    time: float
    final_error: float
    final_sigma: float
    n_replans: int
    plan_time_s: float
    trajectory: list = dc_field(default_factory=list)   # (x, y, t)
    estimates: list = dc_field(default_factory=list)    # (t, xd, yd, sqrt trace P)


def info_weight(cfg, P):
    """Information weight from the current dock uncertainty s = sqrt(trace P).

    Full weight lam0 while s >= 2 * sigma_target, then decreasing linearly to 0
    at s = sigma_target. Keeping the weight at full strength until the estimate
    is nearly good enough matters: an earlier version scaled the weight down in
    proportion to s from the prior, so it was already near 0 at s ~ 20 m and
    the planner stopped gathering information just before it would succeed.
    """
    s = math.sqrt(np.trace(P))
    return cfg.lam0 * min(1.0, max(0.0, (s - cfg.sigma_target) / cfg.sigma_target))


def run(cfg, current, error_model, rng, keep_trajectory=False):
    import time as _time

    dock = np.array(cfg.dock_true, dtype=float)
    d0 = dock + rng.normal(0.0, cfg.prior_sigma, 2)
    ekf = BearingEKF(d0, np.eye(2) * cfg.prior_sigma ** 2)
    grid = Grid(3000.0, cfg.grid_cell)

    pos = np.array(cfg.start, dtype=float)
    t = 0.0
    next_ping = 0.0
    traj = [(pos[0], pos[1], t)]
    ests = [(t, ekf.d[0], ekf.d[1], math.sqrt(np.trace(ekf.P)))]
    n_replans, plan_time = 0, 0.0
    reached = False

    def ping(p, now):
        r = float(np.linalg.norm(dock - p))
        true_b = math.atan2(dock[1] - p[1], dock[0] - p[0])
        beta, rms = error_model.sample_bearing(true_b, r, cfg.snr_1km_db, rng)
        ekf.update(p, beta, rms)
        if keep_trajectory:
            ests.append((now, ekf.d[0], ekf.d[1], math.sqrt(np.trace(ekf.P))))

    def at_goal(p):
        return np.linalg.norm(ekf.d - p) <= cfg.goal_radius

    while t < cfg.t_max and not reached:
        if cfg.planner == "pursuit":
            # Steer at the estimated dock for one ping interval, ignoring the current.
            dx, dy = ekf.d - pos
            h = math.atan2(dy, dx)
            wu, wv = current.velocity(pos[0], pos[1], t)
            dt = cfg.ping_interval
            pos = pos + dt * np.array([cfg.speed * math.cos(h) + wu, cfg.speed * math.sin(h) + wv])
            pos = np.clip(pos, 0.0, 3000.0)
            t += dt
            ping(pos, t)
            if keep_trajectory:
                traj.append((pos[0], pos[1], t))
            reached = at_goal(pos)
            continue

        # Planner-based: freeze the EKF state, plan, execute for replan_interval.
        v_max, _ = ekf.most_uncertain_direction()
        w = np.linalg.eigvalsh(ekf.P)
        if w[-1] < 1.2 * w[0]:
            # Uncertainty is nearly equal in all directions (e.g. the prior):
            # the eigenvector is arbitrary, so treat range as the uncertain
            # direction, since bearings never inform range directly.
            los = ekf.d - pos
            v_max = los / max(np.linalg.norm(los), 1e-9)
        lam = info_weight(cfg, ekf.P) if cfg.planner == "info" else 0.0
        t0 = _time.perf_counter()
        path, _ = plan(grid, current, cfg.speed, tuple(pos), t, tuple(ekf.d), cfg.goal_radius,
                       lam=lam, v_max=tuple(v_max), time_bin=cfg.time_bin,
                       horizon=cfg.t_max - t + 600.0)
        plan_time += _time.perf_counter() - t0
        n_replans += 1
        if path is None or len(path) < 2:
            # The vehicle is between grid nodes and the nearest node is already
            # inside the goal circle (or no path was found): cover the last few
            # meters by heading straight for a point just inside the circle.
            to_est = ekf.d - pos
            dist = float(np.linalg.norm(to_est))
            target = ekf.d - to_est / max(dist, 1e-9) * 0.9 * cfg.goal_radius
            path = [(pos[0], pos[1], t), (target[0], target[1], t)]

        # The first waypoint is the nearest grid node; move there first if needed.
        path[0] = (pos[0], pos[1], t)
        t_stop = t + cfg.replan_interval
        for (x0, y0, ta), (x1, y1, tb) in zip(path[:-1], path[1:]):
            seg_t0 = t
            length = math.hypot(x1 - x0, y1 - y0)
            if length < 1e-6:
                continue
            ex, ey = (x1 - x0) / length, (y1 - y0) / length
            # Re-evaluate speed with the true current at this time (the plan's
            # timing is used only for planning, motion follows the physics).
            done = 0.0
            while done < length - 1e-6:
                wu, wv = current.velocity(pos[0], pos[1], t)
                s = ground_speed_along(ex, ey, wu, wv, cfg.speed)
                if s is None:
                    s = 0.05                      # cannot progress; drift slowly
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
                        break                     # replan, even partway along an edge
            if reached or t >= t_stop:
                break
        if keep_trajectory:
            traj.append((pos[0], pos[1], t))
        if not reached:
            reached = at_goal(pos)

    err = float(np.linalg.norm(ekf.d - dock))
    return Result(success=reached and err <= cfg.success_error, reached=reached, time=t,
                  final_error=err, final_sigma=math.sqrt(np.trace(ekf.P)),
                  n_replans=n_replans, plan_time_s=plan_time,
                  trajectory=traj if keep_trajectory else [],
                  estimates=ests if keep_trajectory else [])
