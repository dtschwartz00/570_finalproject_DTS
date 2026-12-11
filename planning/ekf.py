"""
Extended Kalman Filter (EKF) for estimating stationary dock position from bearings-only measurements.

State:   Dock coordinates d = (xd, yd) in the navigation frame (zero process noise; static target).
Vehicle: Own-ship position p = (x, y) is assumed known, isolating estimation error to the dock.

Measurement Model:
    beta = atan2(yd - y, xd - x) + noise,   noise ~ N(0, sigma^2)
    Jacobian w.r.t. d: H = [-(yd - y), (xd - x)] / r^2

Observability Geometry:
    A single bearing constrains dock position strictly perpendicular to the line of sight (u_perp).
    Information decays with range squared (H scales as 1/r), leaving range along the line of sight
    unobservable without cross-range vehicle motion (parallax).
"""

import numpy as np


def wrap(a):
    """Wrap angle(s) in radians to the principal interval [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class BearingEKF:
    """2D bearings-only Extended Kalman Filter with chi-squared innovation gating."""

    def __init__(self, d0, P0, gate_sigma=3.0):
        self.d = np.array(d0, dtype=float)  # State estimate [xd, yd] (meters)
        self.P = np.array(P0, dtype=float)  # 2x2 state error covariance matrix
        self.gate2 = gate_sigma**2  # Squared Mahalanobis gating threshold
        self.n_accepted = 0  # Count of fused inlier measurements
        self.n_rejected = 0  # Count of gated DSP outliers

    def update(self, p, beta, sigma):
        """
        Fuse a single bearing measurement beta (rad) taken from vehicle position p = (x, y).
        Rejects measurements exceeding gate_sigma standard deviations to filter DSP outliers.
        """
        # Relative vector from vehicle to estimated dock and squared range
        dx, dy = self.d[0] - p[0], self.d[1] - p[1]
        r2 = dx * dx + dy * dy
        if r2 < 1.0:
            return False  # Skip update at near-zero range to avoid Jacobian singularity

        # Measurement Jacobian H = d(beta)/d(d) (shape: (1, 2))
        H = np.array([[-dy / r2, dx / r2]])

        # Wrapped bearing residual (innovation) and scalar innovation variance S
        innov = wrap(beta - np.arctan2(dy, dx))
        S = float((H @ self.P @ H.T)[0, 0]) + sigma**2

        # Normalized Innovation Squared (NIS) outlier gate
        if innov**2 / S > self.gate2:
            self.n_rejected += 1
            return False

        # Kalman gain and state mean update
        K = (self.P @ H.T) / S
        self.d = self.d + (K * innov).ravel()

        # Covariance update via Joseph form to guarantee symmetry and positive definiteness
        I_KH = np.eye(2) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + (K * sigma**2) @ K.T
        self.n_accepted += 1
        return True

    def most_uncertain_direction(self):
        """Return principal uncertainty unit eigenvector and largest eigenvalue of P."""
        w, V = np.linalg.eigh(
            self.P)  # eigh returns eigenvalues in ascending order
        return V[:, -1], w[-1]
