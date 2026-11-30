"""Time-dependent A* on a space-time grid, with an optional information term.

State:   (i, j, k) = grid cell (i, j) and time bin k = floor(t / time_bin).
Actions: move to one of the 8 neighboring cells.
Edge duration: from the current field at departure time (planning.kinematics).

Edge cost:
    c = dt * (1 + lam * (1 - g)),    g in [0, 1]
    g = (v . u_perp)^2 + (v . u_los)^2 * (e . u_perp)^2
where
    v       = most uncertain direction of the dock estimate (unit eigenvector of P)
    u_los   = unit line of sight from the edge midpoint to the estimated dock
    u_perp  = unit vector perpendicular to the line of sight
    e       = unit direction of the edge
A bearing informs the dock position only along u_perp. So:
    - if the worst uncertainty is across the line of sight (v ~ u_perp), any
      bearing helps: the first term is ~1;
    - if it is along the line of sight (range, the usual case for bearing-only
      homing), new information comes from the bearing changing, i.e. from
      motion across the line of sight (parallax): the second term rewards
      edges with e ~ u_perp and gives 0 for driving straight in.
Edges that add no new information cost (1 + lam) times their duration.

Why A* applies (the answer to the instructor's question):
    v_max, lam and the dock estimate are taken from the EKF at the START of
    each search and held fixed during it. Each edge cost then depends only on
    the edge and its departure time, so path cost is a sum of edge costs and
    the principle of optimality holds on the space-time graph. Uncertainty is
    updated between searches, as new bearings arrive (receding horizon).
    The price is that a single plan does not anticipate how its own future
    bearings will shrink the uncertainty (it is myopic about information).

Admissible heuristic:
    every edge costs at least its duration (the penalty is >= 0), and no path
    can move faster than speed + peak current, so
    h = max(0, dist_to_dock_estimate - goal_radius) / (speed + peak_current)
    never overestimates the remaining cost.

Time binning: states whose arrival times fall in the same bin are merged,
keeping the cheapest. This is an approximation that bounds the graph size;
the exact arrival time is still carried along each path.
"""

import heapq
import math

from .kinematics import edge_duration

NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


class Grid:
    def __init__(self, size_m=3000.0, cell_m=50.0):
        self.cell = cell_m
        self.n = int(round(size_m / cell_m)) + 1

    def xy(self, i, j):
        return i * self.cell, j * self.cell

    def nearest(self, x, y):
        i = min(max(int(round(x / self.cell)), 0), self.n - 1)
        j = min(max(int(round(y / self.cell)), 0), self.n - 1)
        return i, j


def plan(grid, field, speed, start_xy, t0, dock_est, goal_radius,
         lam=0.0, v_max=(1.0, 0.0), time_bin=15.0, horizon=4000.0,
         max_expansions=400_000):
    """Plan from start_xy at time t0 to within goal_radius of dock_est.

    Returns (path, stats): path is a list of (x, y, t) waypoints from the start
    cell to the goal, or None if no path is found within the horizon.
    """
    dx_d, dy_d = dock_est
    vx, vy = v_max
    vmax_total = speed + field.peak_speed

    def heuristic(x, y):
        return max(0.0, math.hypot(x - dx_d, y - dy_d) - goal_radius) / vmax_total

    def info_gain(xm, ym, ex, ey):
        lx, ly = dx_d - xm, dy_d - ym
        r = math.hypot(lx, ly)
        if r < 1e-6:
            return 1.0
        ulx, uly = lx / r, ly / r           # line of sight
        upx, upy = -uly, ulx                # perpendicular to the line of sight
        v_perp2 = (vx * upx + vy * upy) ** 2
        v_los2 = (vx * ulx + vy * uly) ** 2
        cross2 = (ex * upx + ey * upy) ** 2
        return v_perp2 + v_los2 * cross2

    si, sj = grid.nearest(*start_xy)
    sx, sy = grid.xy(si, sj)
    start = (si, sj, 0)
    best_g = {start: 0.0}
    arrival = {start: t0}
    parent = {start: None}
    heap = [(heuristic(sx, sy), 0.0, start)]
    expansions = 0
    goal_state = None

    while heap:
        f, g, s = heapq.heappop(heap)
        if g > best_g.get(s, math.inf):
            continue                         # stale heap entry
        i, j, _ = s
        x, y = grid.xy(i, j)
        t = arrival[s]
        if math.hypot(x - dx_d, y - dy_d) <= goal_radius:
            goal_state = s
            break
        expansions += 1
        if expansions > max_expansions:
            break

        for di, dj in NEIGHBORS:
            ni, nj = i + di, j + dj
            if not (0 <= ni < grid.n and 0 <= nj < grid.n):
                continue
            nx, ny = grid.xy(ni, nj)
            dt = edge_duration(x, y, nx, ny, t, field, speed)
            if dt is None:
                continue                     # current too strong to follow this edge
            nt = t + dt
            if nt - t0 > horizon:
                continue
            cost = dt
            if lam > 0.0:
                L = math.hypot(nx - x, ny - y)
                g_e = info_gain(0.5 * (x + nx), 0.5 * (y + ny), (nx - x) / L, (ny - y) / L)
                cost *= 1.0 + lam * (1.0 - g_e)
            ns = (ni, nj, int((nt - t0) // time_bin))
            ng = g + cost
            if ng < best_g.get(ns, math.inf):
                best_g[ns] = ng
                arrival[ns] = nt
                parent[ns] = s
                heapq.heappush(heap, (ng + heuristic(nx, ny), ng, ns))

    stats = dict(expansions=expansions, found=goal_state is not None)
    if goal_state is None:
        return None, stats

    path = []
    s = goal_state
    while s is not None:
        x, y = grid.xy(s[0], s[1])
        path.append((x, y, arrival[s]))
        s = parent[s]
    path.reverse()
    stats["cost"] = best_g[goal_state]
    return path, stats
