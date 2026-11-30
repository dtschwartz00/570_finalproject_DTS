"""Load real hydrophone noise and inject a simulated ping at a chosen SNR.

The MBARI Pacific Sound 256 kHz files are long single-hydrophone WAV recordings.
To build a two-hydrophone array, each channel takes noise from a different,
non-overlapping time in the recording, so the noise is independent across
channels (identical noise would correlate perfectly and inflate accuracy).
"""

import numpy as np
import soundfile as sf


def recording_info(path):
    """Return (sample_rate, n_frames) without loading the file."""
    info = sf.info(path)
    return info.samplerate, info.frames


def load_segment(path, start_s, duration_s):
    """Load duration_s seconds starting at start_s. Returns (x, fs), mean removed."""
    fs, n_frames = recording_info(path)
    start = int(round(start_s * fs))
    n = int(round(duration_s * fs))
    if start + n > n_frames:
        raise ValueError("segment runs past the end of the recording")
    x, fs = sf.read(path, start=start, frames=n, dtype="float64", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    return x - x.mean(), fs


def independent_segments(path, n_samples, n_channels=2, rng=None, min_gap_s=1.0):
    """Draw n_channels noise segments of n_samples each from non-overlapping times.

    Starts are at least min_gap_s apart so the channels' noise is independent.
    Returns an array of shape (n_channels, n_samples).
    """
    rng = np.random.default_rng(rng)
    fs, n_frames = recording_info(path)
    gap = int(min_gap_s * fs)
    max_start = n_frames - n_samples
    if max_start <= gap * n_channels:
        raise ValueError("recording too short for independent segments")

    starts = []
    while len(starts) < n_channels:
        s = int(rng.integers(0, max_start))
        if all(abs(s - other) >= gap + n_samples for other in starts):
            starts.append(s)

    out = np.empty((n_channels, n_samples))
    for i, s in enumerate(starts):
        x, _ = sf.read(path, start=s, frames=n_samples, dtype="float64", always_2d=False)
        if x.ndim > 1:
            x = x[:, 0]
        out[i] = x - x.mean()
    return out


def band_power(x, fs, band):
    """Average power of x within a frequency band (Hz), from its FFT."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    in_band = (f >= band[0]) & (f <= band[1])
    # Parseval: total power = (|X0|^2 + 2*sum|Xk|^2 ...) / N^2; one-sided bins count twice.
    return 2 * np.sum(np.abs(X[in_band]) ** 2) / len(x) ** 2


def add_ping_at_snr(clean_channels, noise_channels, snr_db, fs, ping_len, band=(25e3, 35e3)):
    """Scale the clean ping channels so the in-band SNR equals snr_db, then add noise.

    SNR definition (state this in the report):
        signal power = mean power of the ping over its own duration (ping_len samples),
        noise power  = noise power inside `band`, averaged over both channels.
    Using in-band noise power makes the SNR meaningful: ocean noise is dominated by
    low-frequency shipping that a bandpass filter removes anyway.
    """
    clean = np.asarray(clean_channels, dtype=float)
    noise = np.asarray(noise_channels, dtype=float)

    sig_power = np.sum(clean[0] ** 2) / ping_len
    noise_power = np.mean([band_power(n, fs, band) for n in noise])
    scale = np.sqrt(noise_power * 10 ** (snr_db / 10) / sig_power)
    return clean * scale + noise
