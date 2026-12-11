"""
Time-dependent A* on a 3D space-time grid with an information-gain edge cost.

State:   (i, j, k) -> grid cell (i, j) and discrete time bin k = floor((t - t0) / time_bin).
Actions: 8-connected grid neighbors.
Timing:  Edge durations come from the ambient current field at departure time (planning.kinematics).

Edge Cost Formulation:
    c = dt * (1 + lam * (1 - g)),    g in [0, 1]
    g = (v . u_perp)^2 + (v . u_los)^2 * (e . u_perp)^2

    v      = principal uncertainty axis of the dock estimate (dominant unit eigenvector of P)
    u_los  = unit line-of-sight vector from edge midpoint to estimated dock
    u_perp = unit vector perpendicular to the line of sight
    e      = unit direction vector along the candidate edge

Geometry of Bearing Information:
    A single bearing constrains dock position strictly along u_perp:
    - Cross-track uncertainty (v ~ u_perp): Any measurement reduces uncertainty directly;
      first term approaches 1.
    - Range uncertainty (v ~ u_los, typical in bearing-only homing): Resolving range requires
      parallax (angular rate of change). The second term rewards lateral maneuvers (e ~ u_perp)
      and yields 0 when driving straight along the line of sight.
    - Zero-information edges incur the full penalty cost: (1 + lam) * dt.

Why Standard A* Holds (Receding-Horizon Optimality):
    v_max, lam, and dock_est are frozen from the EKF at the start of each search. With these
    parameters fixed, each edge cost depends solely on spatial coordinates and departure time.
    Path costs remain strictly additive and Markovian on the space-time graph, preserving
    Bellman optimality. Covariance updates occur between replanning cycles as new bearings arrive
    (making each individual search open-loop / myopic regarding future covariance shrinkage).

Admissible Heuristic:
    Since g <= 1 and lam >= 0, every edge costs at least its travel duration dt. No trajectory can
    exceed speed + peak_current, guaranteeing that
        h(x, y) = max(0, dist_to_dock - goal_radius) / (speed + peak_current)
    never overestimates the true remaining cost.

Time Binning:
    States landing in the same discrete time bin k merge, retaining only the lowest-cost path
    to bound state-space expansion. Exact continuous arrival times are still tracked per node.
"""

import heapq
import math

from .kinematics import edge_duration

# 8-connected grid offsets (cardinal + diagonal moves)
NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


class Grid:
    """Uniform 2D Cartesian grid mapping discrete indices (i, j) to world meters (x, y)."""

    def __init__(self, size_m=3000.0, cell_m=50.0):
        self.cell = cell_m
        self.n = int(round(size_m / cell_m)) + 1

    def xy(self, i, j):
        """Convert grid indices (i, j) to world coordinates (meters)."""
        return i * self.cell, j * self.cell

    def nearest(self, x, y):
        """Snap continuous world coordinates (x, y) to the nearest valid grid cell (i, j)."""
        i = min(max(int(round(x / self.cell)), 0), self.n - 1)
        j = min(max(int(round(y / self.cell)), 0), self.n - 1)
        return i, j


def plan(grid, field, speed, start_xy, t0, dock_est, goal_radius,
         lam=0.0, v_max=(1.0, 0.0), time_bin=15.0, horizon=4000.0,
         max_expansions=400_000):
    """
    Run time-dependent A* from start_xy at time t0 to within goal_radius of dock_est.

    Returns (path, stats):
        path:  List of (x, y, t) waypoints from start to goal, or None if search fails/times out.
        stats: Dictionary containing expansion count, success flag, and total path cost.
    """
    dx_d, dy_d = dock_est
    vx, vy = v_max
    vmax_total = speed + field.peak_speed  # Maximum possible ground speed (tailwind bound)

    def heuristic(x, y):
        """Admissible minimum-time lower bound to reach the goal perimeter."""
        return max(0.0, math.hypot(x - dx_d, y - dy_d) - goal_radius) / vmax_total

    def info_gain(xm, ym, ex, ey):
        """Normalized information reward g in [0, 1] evaluated at edge midpoint (xm, ym)."""
        lx, ly = dx_d - xm, dy_d - ym
        r = math.hypot(lx, ly)
        if r < 1e-6:
            return 1.0  # Coincident with estimated dock; bearing sensitivity is singular/maximal

        # Construct local orthonormal frame aligned with line of sight
        ulx, uly = lx / r, ly / r           # Unit line-of-sight vector (toward dock)
        upx, upy = -uly, ulx                # Unit perpendicular vector (cross-range)

        # Project dominant uncertainty eigenvector v_max and edge direction e onto local frame
        v_perp2 = (vx * upx + vy * upy) ** 2
        v_los2 = (vx * ulx + vy * uly) ** 2
        cross2 = (ex * upx + ey * upy) ** 2
        return v_perp2 + v_los2 * cross2

    # Initialize search at start cell and time bin 0
    si, sj = grid.nearest(*start_xy)
    sx, sy = grid.xy(si, sj)
    start = (si, sj, 0)

    best_g = {start: 0.0}      # lowest cost-to-come g(s) per binned state
    arrival = {start: t0}      # exact continuous arrival timestamp t(s)
    parent = {start: None}     # backpointers for path reconstruction
    heap = [(heuristic(sx, sy), 0.0, start)]  # min-heap entries: (f_score, g_score, state)
    expansions = 0
    goal_state = None

    while heap:
        f, g, s = heapq.heappop(heap)

        # skip outdated heap entries superseded by a cheaper path to the same binned state
        if g > best_g.get(s, math.inf):
            continue

        i, j, _ = s
        x, y = grid.xy(i, j)
        t = arrival[s]

        # goal check: entered capture radius around estimated dock
        if math.hypot(x - dx_d, y - dy_d) <= goal_radius:
            goal_state = s
            break

        expansions += 1
        if expansions > max_expansions:
            break

        # Expand 8-connected spatial neighbors
        for di, dj in
