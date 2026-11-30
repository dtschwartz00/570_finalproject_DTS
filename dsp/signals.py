def make_ping(fs, f0, duration, buffer_len):
    """Hann-windowed tone burst centered in a zero-padded buffer. Returns 1D array."""


def fractional_delay(x, tau, fs):
    """Delay x by tau seconds (can be a fraction of a sample) via FFT phase ramp."""


def simulate_pair(ping, theta_deg, d, c, fs):
    """Return (ch0, ch1): ch1 delayed by tau = d*sin(theta)/c relative to ch0."""
