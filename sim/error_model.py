"""Bearing noise for the planner simulation, driven by the DSP error model.

The DSP pipeline (notebooks/dsp_pipeline.py) measures, for each in-band SNR,
the RMS bearing error of good estimates and the rate of outliers (estimates
off by more than 10 deg). Here a simple sonar equation turns range into SNR,
and each simulated bearing is drawn from that model:
    with probability p_out(SNR): an outlier, uniform in +/-90 deg of error
    otherwise: Gaussian error with std rms(SNR)
"""

import json
import math
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "bearing_error_model.json"

# Spreading + absorption for a ~30 kHz ping in seawater.
ABSORPTION_DB_PER_KM = 8.0


class BearingErrorModel:
    def __init__(self, path=MODEL_PATH):
        with open(path) as fh:
            m = json.load(fh)
        method = m["methods"][m["planner_method"]]
        self.snr = np.array(m["snr_db"], dtype=float)
        rms = np.array([np.nan if v is None else v for v in method["rms_deg_inliers"]], dtype=float)
        # Where the DSP had too many outliers to trust the inlier RMS, use the
        # spread of a guess within +/-10 deg (about 5.8 deg).
        self.rms = np.where(np.isnan(rms), 5.8, rms)
        self.p_out = np.array(method["outlier_rate"], dtype=float)
        self.source = m.get("recording", "unknown")

    def snr_at_range(self, r_m, snr_1km_db):
        """In-band SNR at range r: spherical spreading plus absorption, referenced to 1 km."""
        r = max(r_m, 10.0)
        return snr_1km_db - 20 * math.log10(r / 1000.0) - ABSORPTION_DB_PER_KM * (r - 1000.0) / 1000.0

    def stats(self, snr_db):
        """(rms error in radians, outlier probability) at this SNR."""
        rms = np.interp(snr_db, self.snr, self.rms)
        p = np.interp(snr_db, self.snr, self.p_out)
        return math.radians(rms), float(p)

    def sample_bearing(self, true_bearing, r_m, snr_1km_db, rng):
        """Draw a noisy bearing (rad). Also returns the rms (rad) to give the EKF."""
        rms, p_out = self.stats(self.snr_at_range(r_m, snr_1km_db))
        if rng.random() < p_out:
            err = rng.uniform(-math.pi / 2, math.pi / 2)
        else:
            err = rng.normal(0.0, rms)
        return true_bearing + err, rms
