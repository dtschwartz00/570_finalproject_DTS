"""Signal generation and time-delay estimation for a two-hydrophone array.

Sign convention:
    theta = 0 deg is broadside (the source is perpendicular to the array axis).
    Positive theta means the source is closer to hydrophone 0, so the ping
    reaches hydrophone 1 later: tau = d * sin(theta) / c > 0, and ch1 lags ch0.
"""

import numpy as np
from scipy.signal import correlate, correlation_lags
from scipy.signal.windows import hann


def make_ping(fs, f0, duration, buffer_len):
    """Hann-windowed tone burst centered in a zero-padded buffer.

    Args:
        fs: sampling rate (Hz)
        f0: tone frequency (Hz)
        duration: ping length (s)
        buffer_len: total buffer length (samples)
    Returns:
        1D array of length buffer_len.
    """
    n_ping = int(round(duration * fs))
    if n_ping > buffer_len:
        raise ValueError("ping is longer than buffer")

    t = np.arange(n_ping) / fs
    windowed_ping = np.sin(2 * np.pi * f0 * t) * hann(n_ping)

    buffer = np.zeros(buffer_len)
    start = (buffer_len - n_ping) // 2
    buffer[start:start + n_ping] = windowed_ping
    return buffer


def fractional_delay(x, tau, fs):
    """Delay x by tau seconds (may be a fraction of a sample) via an FFT phase ramp.

    A delay of tau multiplies the spectrum by exp(-j 2 pi f tau). The FFT treats
    the signal as periodic, so x must be zero-padded enough that the delayed
    pulse does not wrap around the end of the buffer.
    """
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return np.fft.irfft(X * np.exp(-2j * np.pi * f * tau), n=len(x))


def simulate_pair(ping, theta_deg, d, c, fs):
    """Return (ch0, ch1), with ch1 delayed by tau = d*sin(theta)/c relative to ch0."""
    tau = d * np.sin(np.radians(theta_deg)) / c
    return ping.copy(), fractional_delay(ping, tau, fs)


def estimate_delay(ch0, ch1, fs, max_lag=None, interpolate=True):
    """Estimate how much ch1 lags ch0 (seconds) from the cross-correlation peak.

    Args:
        max_lag: physical delay limit in samples, d/c * fs (may be fractional).
            Only peaks with |lag| <= max_lag are considered. A narrowband ping
            has correlation peaks one carrier period apart, so searching
            outside the physical range can pick the wrong cycle.
        interpolate: if True, refine the peak with a parabola through the
            peak and its two neighbors (sub-sample resolution).
    """
    r = correlate(ch1, ch0, mode="full")
    lags = correlation_lags(len(ch1), len(ch0), mode="full")

    if max_lag is None:
        k = int(np.argmax(r))
    else:
        # Search only physically possible lags, but keep the full array so
        # the interpolation can still use the neighbors of an edge peak.
        allowed = np.flatnonzero(np.abs(lags) <= max_lag)
        k = int(allowed[np.argmax(r[allowed])])
    peak = float(lags[k])

    if interpolate and 0 < k < len(r) - 1:
        y0, y1, y2 = r[k - 1], r[k], r[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            peak += 0.5 * (y0 - y2) / denom

    return peak / fs


def gcc_phat_delay(ch0, ch1, fs, max_lag=None, band=None, upsample=16):
    """Estimate how much ch1 lags ch0 (seconds) with GCC-PHAT.

    PHAT divides the cross-spectrum by its magnitude, keeping only phase, which
    sharpens the correlation peak toward a spike at the true delay. It also
    gives every frequency equal weight, so out-of-band noise gets boosted;
    passing `band` (low, high) in Hz zeroes the weights outside the ping band
    (band-limited GCC-PHAT), which avoids that.

    The cross-spectrum is zero-padded by `upsample` before the inverse FFT,
    which interpolates the correlation (finer lag grid); a parabola then
    refines the peak further.
    """
    n = len(ch0) + len(ch1)           # zero-pad to avoid circular wrap-around
    X0 = np.fft.rfft(ch0, n=n)
    X1 = np.fft.rfft(ch1, n=n)
    R = X1 * np.conj(X0)
    R /= np.abs(R) + 1e-12

    if band is not None:
        f = np.fft.rfftfreq(n, 1 / fs)
        R[(f < band[0]) | (f > band[1])] = 0

    n_up = n * upsample
    r = np.fft.irfft(R, n=n_up)
    # Reorder so lags run from negative to positive (in upsampled samples).
    r = np.concatenate((r[-n_up // 2:], r[:n_up // 2]))
    lags = np.arange(-n_up // 2, n_up // 2) / upsample   # in original samples

    if max_lag is None:
        k = int(np.argmax(r))
    else:
        allowed = np.flatnonzero(np.abs(lags) <= max_lag)
        k = int(allowed[np.argmax(r[allowed])])
    peak = lags[k]

    if 0 < k < len(r) - 1:
        y0, y1, y2 = r[k - 1], r[k], r[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            peak += 0.5 * (y0 - y2) / denom / upsample

    return peak / fs


def gate_on_ping(ch0, ch1, ping_len, width=None, taper=0.25):
    """Keep only a short window around the ping and zero the rest (time gating).

    The ping fills only a small part of the buffer; correlating the noise-only
    remainder adds error. This finds the ping from the smoothed envelope
    (|analytic signal|) of both channels, then applies the same tapered (Tukey)
    window to both channels, so their relative delay is unchanged.
    Apply after bandpass filtering, so low-frequency noise does not set the envelope.
    """
    from scipy.signal import hilbert
    from scipy.signal.windows import tukey

    width = 2 * ping_len if width is None else width
    env = np.abs(hilbert(ch0)) + np.abs(hilbert(ch1))
    env = np.convolve(env, np.ones(ping_len) / ping_len, mode="same")
    center = int(np.argmax(env))
    start = min(max(0, center - width // 2), len(ch0) - width)
    w = np.zeros(len(ch0))
    w[start:start + width] = tukey(width, taper)
    return ch0 * w, ch1 * w


def delay_to_bearing(tau, d, c):
    """Invert tau = d*sin(theta)/c. Returns theta in degrees."""
    return np.degrees(np.arcsin(np.clip(tau * c / d, -1.0, 1.0)))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fs = 256_000
    x = make_ping(fs, 30_000, 0.002, 5120)

    t_ms = np.arange(len(x)) / fs * 1000
    freqs_khz = np.fft.rfftfreq(len(x), 1 / fs) / 1000
    mag_db = 20 * np.log10(np.abs(np.fft.rfft(x)) + 1e-12)
    mag_db -= mag_db.max()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    ax1.plot(t_ms, x)
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Amplitude")
    ax1.set_title("Hann-windowed 30 kHz ping")

    ax2.plot(freqs_khz, mag_db)
    ax2.set_xlim(0, 60)
    ax2.set_ylim(-100, 5)
    ax2.set_xlabel("Frequency (kHz)")
    ax2.set_ylabel("Magnitude (dB, normalized)")
    ax2.set_title("Ping spectrum")

    plt.tight_layout()
    plt.savefig("figures/ping_time_and_spectrum.png", dpi=150)
    plt.show()
