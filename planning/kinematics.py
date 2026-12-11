"""
Kinematic AUV model: constant thrust speed through the water, plus ambient current.

Ground velocity = water-relative velocity + current velocity.
To track a straight line, the vehicle crabs into the cross-current so the resultant
velocity vector aligns strictly with the target edge.
"""

import math


def ground_speed_along(ex, ey, wu, wv, speed):
    """
    Compute effective ground speed along unit vector (ex, ey) under current (wu, wv).
    Returns None if the current overpowers the AUV or prevents forward progress.
    """
    # Project current onto edge unit vector e = (ex, ey) and normal e_perp = (-ey, ex)
    a = wu * ex + wv * ey  # Along-edge current component (tailwind/headwind)
    c = -wu * ey + wv * ex  # Cross-edge current component (drift)

    # Abort if cross-current exceeds max vehicle speed (cannot hold the line)
    if c * c >= speed * speed:
        return None

    # Deduct cross-current cancellation effort; remaining speed drives forward progress
    s = a + math.sqrt(speed * speed - c * c)

    # Require positive forward ground speed (> 0.05 m/s threshold to prevent stalling)
    return s if s > 0.05 else None


def heading_for_edge(ex, ey, wu, wv, speed):
    """
    Calculate required heading angle (radians) to crab along unit direction (ex, ey).
    """
    # Isolate cross-track current component
    c = -wu * ey + wv * ex

    # Remaining forward speed budget after canceling cross-track drift
    along = math.sqrt(max(speed * speed - c * c, 0.0))

    # Construct water-relative velocity vector: v_water = along * e - c * e_perp
    # Expanding e_perp = (-ey, ex) gives components (along*ex + c*ey, along*ey - c*ex)
    hx, hy = along * ex + c * ey, along * ey - c * ex
    return math.atan2(hy, hx)


def edge_duration(x0, y0, x1, y1, t0, field, speed):
    """
    Compute traversal time (s) for segment (x0, y0) -> (x1, y1) starting at time t0.
    Samples current at the spatial midpoint (quasi-steady assumption over short edges).
    """
    # Compute segment length and unit direction vector
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    ex, ey = dx / length, dy / length

    # Query ambient current at edge midpoint and departure time
    wu, wv = field.velocity(0.5 * (x0 + x1), 0.5 * (y0 + y1), t0)

    # Compute ground speed and resulting travel time
    s = ground_speed_along(ex, ey, wu, wv, speed)
    return None if s is None else length / s
