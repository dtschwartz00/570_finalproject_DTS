"""Write a SYNTHETIC stand-in for an MBARI recording, for testing only.

This is NOT real data and must not appear in report figures. It mimics the
ingredients of real ocean noise at 256 kHz so the pipeline can be tested
before the real file is downloaded:
    - broadband background falling off with frequency (roughly 1/f)
    - low-frequency ship tones (harmonics of ~60 Hz)
    - impulsive broadband clicks, like snapping shrimp

Usage:  python notebooks/make_test_noise.py OUTPUT.wav [seconds]
"""

import sys

import numpy as np
import soundfile as sf

FS = 256_000


def make_noise(seconds, rng):
    n = int(seconds * FS)
    # 1/f-ish background: shape white noise in the frequency domain.
    W = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    W /= np.sqrt(np.maximum(f, 20.0))
    x = np.fft.irfft(W, n=n)
    x /= np.std(x)

    # Ship tones: a few harmonics of a slowly wandering ~60 Hz fundamental.
    t = np.arange(n) / FS
    for h, amp in [(1, 1.5), (2, 0.8), (3, 0.5), (5, 0.3)]:
        x += amp * np.sin(2 * np.pi * 60 * h * t + rng.uniform(0, 2 * np.pi))

    # Snapping-shrimp-like clicks: short decaying broadband impulses.
    n_clicks = int(seconds * 40)
    click_len = 64
    env = np.exp(-np.arange(click_len) / 8)
    for s in rng.integers(0, n - click_len, n_clicks):
        x[s:s + click_len] += rng.uniform(2, 8) * rng.standard_normal(click_len) * env

    return 0.1 * x / np.max(np.abs(x))


if __name__ == "__main__":
    out = sys.argv[1]
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    sf.write(out, make_noise(seconds, np.random.default_rng(0)), FS, subtype="PCM_24")
    print(f"wrote {seconds:.0f} s of synthetic test noise to {out}")
