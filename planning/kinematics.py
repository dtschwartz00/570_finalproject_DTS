"""Kinematic AUV model: constant speed through the water, plus the current.

Ground velocity = vehicle velocity through water + current velocity.
To follow a straight edge, the vehicle points its heading so that the sum
of the two lies along the edge (it "crabs" into a cross-current).
"""

import math


def ground_speed_along(ex, ey, wu, wv, speed):
    """Ground speed along unit direction (ex, ey) given current (wu, wv).

    Decompose the current into along-edge (a) and cross-edge (c) parts.
    The vehicle must cancel c with its own velocity, leaving
    sqrt(speed^2 - c^2) of its speed for moving along the edge.
    Returns None if the edge cannot be followed (cross-current too strong,
    or the net along-edge speed is not positive).
    """
    a = wu * ex + wv * ey
    c = -wu * ey + wv * ex
    if c * c >= speed * speed:
        return None
    s = a + math.sqrt(speed * speed - c * c)
    return s if s > 0.05 else None


def heading_for_edge(ex, ey, wu, wv, speed):
    """Heading (radians) the vehicle points to track direction (ex, ey)."""
    c = -wu * ey + wv * ex
    along = math.sqrt(max(speed * speed - c * c, 0.0))
    # Vehicle velocity = along * e - c * e_perp, with e_perp = (-ey, ex).
    hx, hy = along * ex + c * ey, along * ey - c * ex
    return math.atan2(hy, hx)


def edge_duration(x0, y0, x1, y1, t0, field, speed):
    """Time to travel the straight edge (x0, y0) -> (x1, y1) departing at t0.

    The current is evaluated at the edge midpoint at departure time; with
    edges of tens of meters and currents that change over tens of minutes,
    the change during one edge is negligible.
    """
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    ex, ey = dx / length, dy / length
    wu, wv = field.velocity(0.5 * (x0 + x1), 0.5 * (y0 + y1), t0)
    s = ground_speed_along(ex, ey, wu, wv, speed)
    return None if s is None else length / s
