"""Noise-free bearing check: recover known bearings from a simulated hydrophone pair.

Run from the repo root:  python notebooks/check_bearing.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsp.signals import (delay_to_bearing, estimate_delay, fractional_delay,
                         make_ping, simulate_pair)

FS = 256_000      # sampling rate (Hz), matches MBARI full-bandwidth data
F0 = 30_000       # ping frequency (Hz)
C = 1500.0        # speed of sound in water (m/s)
D = 0.025         # hydrophone spacing (m), half a wavelength at 30 kHz
MAX_LAG = D / C * FS   # physical delay limit, in samples (fractional is fine)

ping = make_ping(FS, F0, 0.002, 5120)

# 1. Fractional delay sanity check: delay by 10.5 samples and compare.
delayed = fractional_delay(ping, 10.5 / FS, FS)
t_ms = np.arange(len(ping)) / FS * 1000
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(t_ms, ping, label="original")
ax.plot(t_ms, delayed, label="delayed 10.5 samples", alpha=0.8)
ax.set_xlim(8.6, 11.4)
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Amplitude")
ax.legend()
plt.tight_layout()
plt.savefig("figures/fractional_delay_check.png", dpi=150)

# 2. Spot check at 0, +30, -30 degrees.
print(f"Max physical delay: {D / C * FS:.2f} samples")
print(f"{'true':>6} {'integer peak':>13} {'interpolated':>13}")
for theta in (0, 30, -30):
    ch0, ch1 = simulate_pair(ping, theta, D, C, FS)
    est_int = delay_to_bearing(estimate_delay(ch0, ch1, FS, MAX_LAG, interpolate=False), D, C)
    est_par = delay_to_bearing(estimate_delay(ch0, ch1, FS, MAX_LAG, interpolate=True), D, C)
    print(f"{theta:6.1f} {est_int:13.2f} {est_par:13.2f}")

# 3. Sweep -60..60 deg: integer-lag staircase vs parabolic interpolation.
thetas = np.linspace(-60, 60, 241)
est_int, est_par = [], []
for theta in thetas:
    ch0, ch1 = simulate_pair(ping, theta, D, C, FS)
    est_int.append(delay_to_bearing(estimate_delay(ch0, ch1, FS, MAX_LAG, False), D, C))
    est_par.append(delay_to_bearing(estimate_delay(ch0, ch1, FS, MAX_LAG, True), D, C))
est_int, est_par = np.array(est_int), np.array(est_par)

print(f"\nMax abs error, integer peak:  {np.max(np.abs(est_int - thetas)):.2f} deg")
print(f"Max abs error, interpolated:  {np.max(np.abs(est_par - thetas)):.2f} deg")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax1.plot(thetas, thetas, "k--", lw=1, label="true")
ax1.plot(thetas, est_int, label="integer peak")
ax1.plot(thetas, est_par, label="parabolic interpolation")
ax1.set_ylabel("Estimated bearing (deg)")
ax1.legend()
ax1.set_title("Noise-free bearing estimate, d = 2.5 cm, fs = 256 kHz")

ax2.plot(thetas, est_int - thetas, label="integer peak")
ax2.plot(thetas, est_par - thetas, label="parabolic interpolation")
ax2.axhline(0, color="k", lw=0.5)
ax2.set_xlabel("True bearing (deg)")
ax2.set_ylabel("Error (deg)")
ax2.legend()

plt.tight_layout()
plt.savefig("figures/bearing_staircase.png", dpi=150)
plt.show()
