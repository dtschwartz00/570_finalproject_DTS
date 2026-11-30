"""FIR bandpass filter design (Kaiser window method) and zero-delay filtering."""

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord


def design_bandpass(fs, f_lo=28e3, f_hi=32e3, transition=3e3, atten_db=40.0):
    """Design a linear-phase FIR bandpass filter from specs with the Kaiser window.

    Specs:
        passband:   f_lo .. f_hi
        stopbands:  below f_lo - transition and above f_hi + transition
        stopband attenuation >= atten_db (Kaiser ripple spec, also bounds passband ripple)

    kaiserord() turns (atten_db, transition width) into the required number of
    taps and the Kaiser beta. The tap count is forced odd (Type I linear phase),
    so the filter delays every frequency by exactly (numtaps - 1) / 2 samples.

    Returns:
        taps (1D array), info (dict of the design numbers for the report)
    """
    nyq = fs / 2
    numtaps, beta = kaiserord(atten_db, transition / nyq)
    if numtaps % 2 == 0:
        numtaps += 1
    # firwin's cutoffs are the -6 dB points, so place them mid-transition.
    cutoffs = [f_lo - transition / 2, f_hi + transition / 2]
    taps = firwin(numtaps, cutoffs, window=("kaiser", beta), pass_zero=False, fs=fs)
    info = dict(numtaps=numtaps, beta=beta, cutoffs_hz=cutoffs,
                group_delay_samples=(numtaps - 1) / 2)
    return taps, info


def apply_zero_delay(x, taps):
    """Filter x with a linear-phase FIR and remove its group delay.

    Convolving with mode='same' centers the output, which cancels the
    (numtaps - 1) / 2 sample delay of an odd-length linear-phase filter.
    For TDOA, both channels pass through the same filter, so any common
    delay would cancel anyway; centering just keeps plots aligned.
    """
    return fftconvolve(x, taps, mode="same")
