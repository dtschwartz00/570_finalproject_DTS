"""Extended Kalman filter for the dock position from bearing-only measurements.

State: dock position d = (xd, yd), assumed stationary.
The vehicle's own position p is known in its navigation frame, so the
unknown is where the dock is relative to the vehicle.

Measurement: beta = atan2(yd - y, xd - x) + noise, noise std sigma (rad).
Jacobian w.r.t. d: H = [-(yd - y), (xd - x)] / r^2.
A single bearing only informs the direction perpendicular to the line of
sight, and less so at long range (H scales as 1/r).
"""

import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class BearingEKF:
    def __init__(self, d0, P0, gate_sigma=3.0):
        self.d = np.array(d0, dtype=float)
        self.P = np.array(P0, dtype=float)
        self.gate2 = gate_sigma ** 2
        self.n_accepted = 0
        self.n_rejected = 0

    def update(self, p, beta, sigma):
        """Fuse one bearing beta (rad) measured from vehicle position p.

        Measurements whose innovation exceeds gate_sigma standard deviations
        are rejected, which removes most outlier bearings from the DSP.
        """
        dx, dy = self.d[0] - p[0], self.d[1] - p[1]
        r2 = dx * dx + dy * dy
        if r2 < 1.0:
            return False
        H = np.array([[-dy / r2, dx / r2]])
        innov = wrap(beta - np.arctan2(dy, dx))
        S = float((H @ self.P @ H.T)[0, 0]) + sigma ** 2
        if innov ** 2 / S > self.gate2:
            self.n_rejected += 1
            return False
        K = (self.P @ H.T) / S
        self.d = self.d + (K * innov).ravel()
        I_KH = np.eye(2) - K @ H
        # Joseph form keeps P symmetric and positive definite.
        self.P = I_KH @ self.P @ I_KH.T + (K * sigma ** 2) @ K.T
        self.n_accepted += 1
        return True

    def most_uncertain_direction(self):
        """Unit eigenvector of P with the largest eigenvalue, and that eigenvalue."""
        w, V = np.linalg.eigh(self.P)
        return V[:, -1], w[-1]
