"""Full DSP pipeline on a real hydrophone recording: all EC516 figures + error model.

Usage (from the repo root):
    python notebooks/dsp_pipeline.py PATH_TO_RECORDING.wav [--trials 200]

Produces, in figures/:
    noise_spectrogram.png      raw recording, first 60 s
    filter_response.png        Kaiser FIR bandpass magnitude + phase
    ping_in_noise.png          one trial: spectrograms before/after filtering
    correlation_compare.png    cross-correlation vs GCC-PHAT on one noisy trial
    bearing_error_vs_snr.png   RMS bearing error and outlier rate vs SNR
and results/bearing_error_model.json (the error model the planner uses).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Sized for a 3.3 in report column: small figures, readable fonts.
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "figure.dpi": 100,
    "savefig.dpi": 300
})
import numpy as np
from scipy.signal import correlate, correlation_lags, freqz, spectrogram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsp.filters import apply_zero_delay, design_bandpass
from dsp.noise import (add_ping_at_snr, independent_segments, load_segment,
                       recording_info)
from dsp.signals import (delay_to_bearing, estimate_delay, gate_on_ping,
                         gcc_phat_delay, make_ping, simulate_pair)

F0 = 30_000  # ping frequency (Hz)
C = 1500.0  # speed of sound (m/s)
D = 0.025  # hydrophone spacing (m), lambda/2 at 30 kHz
PING_S = 0.002  # ping duration (s)
BUF = 5120  # samples per trial (20 ms at 256 kHz)
BAND = (25e3, 35e3)  # ping band used for SNR and band-limited PHAT
OUTLIER_DEG = 10.0  # an estimate this far off counts as an outlier
EXAMPLE_SNR = 5.0  # SNR for the single-trial example figures (dB)
PLANNER_METHOD = "xcorr, filtered + gated"

FIG = ROOT / "figures"
RES = ROOT / "results"


def spec_db(x, fs, nperseg):
    f, t, S = spectrogram(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    return f / 1000, t, 10 * np.log10(S + 1e-20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--spec-start",
        type=float,
        default=0.0,
        help="start time (s) of the 60 s spectrogram, e.g. to show an event")
    ap.add_argument(
        "--tag",
        default=None,
        help="write to figures/<tag>/ and results/<tag>/ instead, so another "
        "recording does not overwrite the planner's error model")
    args = ap.parse_args()
    global FIG, RES
    if args.tag:
        FIG, RES = FIG / args.tag, RES / args.tag
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    fs, n_frames = recording_info(args.wav)
    print(f"Recording: {fs} Hz, {n_frames / fs:.1f} s")
    if fs / 2 <= BAND[1]:
        raise SystemExit(
            f"Sample rate {fs} Hz cannot contain a {F0 / 1000:.0f} kHz ping.")
    max_lag = D / C * fs

    # 1. Spectrogram of the raw recording.
    spec_start = min(max(args.spec_start, 0.0), max(n_frames / fs - 60.0, 0.0))
    x, _ = load_segment(args.wav, spec_start, min(60.0, n_frames / fs))
    f, t, S = spec_db(x, fs, 8192)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    m = ax.pcolormesh(t + spec_start,
                      f,
                      S,
                      shading="auto",
                      vmin=np.percentile(S, 5),
                      vmax=np.percentile(S, 99.5))
    ax.axhspan(BAND[0] / 1000,
               BAND[1] / 1000,
               color="w",
               alpha=0.15,
               label="ping band")
    ax.set(xlabel="Time in recording (s)",
           ylabel="Frequency (kHz)",
           title="Raw hydrophone recording")
    fig.colorbar(m, ax=ax, label="Power (dB)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "noise_spectrogram.png", dpi=300)
    plt.close(fig)

    # 2. Filter design and response.
    taps, info = design_bandpass(fs)
    print(f"Filter: {info['numtaps']} taps, Kaiser beta = {info['beta']:.2f}, "
          f"group delay = {info['group_delay_samples']:.0f} samples")
    w, h = freqz(taps, worN=16384, fs=fs)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True)
    a1.plot(w / 1000, 20 * np.log10(np.abs(h) + 1e-12))
    a1.axhline(-40, color="r", ls="--", lw=1, label="-40 dB spec")
    for edge in (25, 35):
        a1.axvline(edge, color="gray", ls=":", lw=1)
    a1.set(
        ylabel="Magnitude (dB)",
        ylim=(-100, 5),
        title=
        f"Kaiser FIR bandpass: {info['numtaps']} taps, beta = {info['beta']:.2f}"
    )
    a1.legend()
    passband = (w >= 28e3) & (w <= 32e3)
    a2.plot(w[passband] / 1000, np.unwrap(np.angle(h[passband])))
    a2.set(xlabel="Frequency (kHz)",
           ylabel="Phase (rad), passband",
           title="Linear phase across the passband")
    a1.set_xlim(0, 60)
    fig.tight_layout()
    fig.savefig(FIG / "filter_response.png", dpi=300)
    plt.close(fig)

    # 3. One example trial at low SNR: before/after filtering.
    ping = make_ping(fs, F0, PING_S, BUF)
    ping_len = int(round(PING_S * fs))
    theta_ex = 25.0
    clean = np.array(simulate_pair(ping, theta_ex, D, C, fs))
    noise = independent_segments(args.wav, BUF, rng=rng)
    noisy = add_ping_at_snr(clean, noise, EXAMPLE_SNR, fs, ping_len, BAND)
    filt = np.array([apply_zero_delay(ch, taps) for ch in noisy])

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4), sharex="col")
    t_ms = np.arange(BUF) / fs * 1000
    for col, (sig, name) in enumerate([(noisy[0], "Before filtering"),
                                       (filt[0], "After filtering")]):
        axes[0, col].plot(t_ms, sig, lw=0.6)
        axes[0, col].set(title=f"{name} (in-band SNR = {EXAMPLE_SNR:+.0f} dB)",
                         ylabel="Amplitude")
        f, t, S = spec_db(sig, fs, 256)
        axes[1, col].pcolormesh(t * 1000,
                                f,
                                S,
                                shading="auto",
                                vmin=np.percentile(S, 20),
                                vmax=S.max())
        axes[1, col].set(xlabel="Time (ms)",
                         ylabel="Frequency (kHz)",
                         ylim=(0, 60))
    fig.tight_layout()
    fig.savefig(FIG / "ping_in_noise.png", dpi=300)
    plt.close(fig)

    # 4. Correlation shapes on that trial: raw xcorr, filtered xcorr, band-limited PHAT.
    lags = correlation_lags(BUF, BUF)
    near = np.abs(lags) <= 40
    true_lag = D * np.sin(np.radians(theta_ex)) / C * fs
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for sig, name in [(noisy, "cross-correlation, unfiltered"),
                      (filt, "cross-correlation, filtered")]:
        r = correlate(sig[1], sig[0])
        ax.plot(lags[near], r[near] / np.max(np.abs(r[near])), label=name)
    n = 2 * BUF
    R = np.fft.rfft(noisy[1], n) * np.conj(np.fft.rfft(noisy[0], n))
    R /= np.abs(R) + 1e-12
    fr = np.fft.rfftfreq(n, 1 / fs)
    R[(fr < BAND[0]) | (fr > BAND[1])] = 0
    rp = np.fft.irfft(R, n)
    rp = np.concatenate((rp[-BUF:], rp[:BUF]))
    lp = np.arange(-BUF, BUF)
    nearp = np.abs(lp) <= 40
    ax.plot(lp[nearp],
            rp[nearp] / np.max(np.abs(rp[nearp])),
            label="GCC-PHAT, band-limited")
    ax.axvline(true_lag, color="k", ls="--", lw=1, label="true delay")
    ax.axvspan(-max_lag,
               max_lag,
               color="gray",
               alpha=0.1,
               label="physically possible")
    ax.set(xlabel="Lag (samples)", ylabel="Normalized correlation")
    ax.legend(fontsize=7,
              loc="upper center",
              bbox_to_anchor=(0.5, -0.25),
              ncol=2,
              frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "correlation_compare.png", dpi=300)
    plt.close(fig)

    # 5. Monte Carlo sweep over SNR.
    # Each method gets the raw (r), filtered (f) or filtered+gated (g) channels.
    methods = {
        "xcorr, unfiltered":
        lambda r, f, g: estimate_delay(r[0], r[1], fs, max_lag),
        "xcorr, Kaiser filtered":
        lambda r, f, g: estimate_delay(f[0], f[1], fs, max_lag),
        PLANNER_METHOD:
        lambda r, f, g: estimate_delay(g[0], g[1], fs, max_lag),
        "GCC-PHAT, band-limited":
        lambda r, f, g: gcc_phat_delay(r[0], r[1], fs, max_lag, band=BAND),
    }
    snrs = np.arange(-25, 16, 2.5)
    errors = {name: np.zeros((len(snrs), args.trials)) for name in methods}

    for i, snr in enumerate(snrs):
        for k in range(args.trials):
            theta = rng.uniform(-60, 60)
            clean = np.array(simulate_pair(ping, theta, D, C, fs))
            noise = independent_segments(args.wav, BUF, rng=rng)
            noisy = add_ping_at_snr(clean, noise, snr, fs, ping_len, BAND)
            filt = [apply_zero_delay(ch, taps) for ch in noisy]
            gated = gate_on_ping(filt[0], filt[1], ping_len)
            for name, fn in methods.items():
                tau = fn(noisy, filt, gated)
                errors[name][i, k] = delay_to_bearing(tau, D, C) - theta
        print(f"SNR {snr:6.1f} dB done")

    def summarize(e):
        good = np.abs(e) <= OUTLIER_DEG
        p_out = 1 - good.mean(axis=1)
        rms_good = np.array([
            np.sqrt(np.mean(row[g]**2)) if g.any() else np.nan
            for row, g in zip(e, good)
        ])
        # When most estimates are outliers, the inliers are just lucky guesses
        # (uniform within +/-10 deg gives about 5.8 deg RMS), so hide those points.
        rms_good[p_out > 0.5] = np.nan
        return rms_good, p_out

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.8), sharex=True)
    model = {
        "snr_db": snrs.tolist(),
        "outlier_threshold_deg": OUTLIER_DEG,
        "definition":
        "in-band SNR over 25-35 kHz; theta uniform in [-60, 60] deg",
        "methods": {}
    }
    for name, e in errors.items():
        rms, p_out = summarize(e)
        a1.semilogy(snrs, rms, marker="o", ms=3, label=name)
        a2.plot(snrs, p_out, marker="o", ms=3, label=name)
        model["methods"][name] = {
            "rms_deg_inliers": np.round(rms, 3).tolist(),
            "outlier_rate": np.round(p_out, 3).tolist()
        }
    a1.set(ylabel="Inlier RMS error (deg)")
    a1.grid(True, which="both", alpha=0.3)
    a1.legend(fontsize=7)
    a2.set(xlabel="In-band SNR (dB)", ylabel="Outlier rate")
    a2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "bearing_error_vs_snr.png", dpi=300)
    plt.close(fig)

    model["planner_method"] = PLANNER_METHOD
    model["recording"] = Path(args.wav).name
    with open(RES / "bearing_error_model.json", "w") as fh:
        json.dump(model, fh, indent=2)
    print(
        f"Saved figures to {FIG} and the error model to {RES / 'bearing_error_model.json'}"
    )


if __name__ == "__main__":
    main()
