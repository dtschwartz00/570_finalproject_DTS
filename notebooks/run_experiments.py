"""All ME570 experiments and figures.

Usage (from the repo root):
    python notebooks/run_experiments.py              # full run
    python notebooks/run_experiments.py --seeds 5    # quick check

Needs results/bearing_error_model.json from notebooks/dsp_pipeline.py.
To redraw the figures from saved results without rerunning, use main_results.py.

Outputs:
    results/main_comparison.csv       one row per run
    results/summary.csv               mean/std per condition and planner
    figures/main_comparison.png       success, time, error per condition
    figures/lambda_sweep.png          travel time vs localization trade-off
    figures/replan_sweep.png          effect of replanning interval (myopia)
    figures/example_trajectories.png  the three planners in one scenario
    figures/ekf_parallax_demo.png     why driving straight in fails
"""

import argparse
import csv
import itertools
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.currents import make_field
from planning.ekf import BearingEKF
from sim.error_model import BearingErrorModel
from sim.homing import Config, run

FIG = ROOT / "figures"
RES = ROOT / "results"
V = 1.5
PLANNERS = {
    "pursuit": "Direct pursuit",
    "flow": "Flow-aware A*",
    "info": "Information-aware A* (ours)"
}
COLORS = {"pursuit": "#7f7f7f", "flow": "#1f77b4", "info": "#d62728"}


def one_run(job):
    """Run one simulation. job = dict of parameters (picklable for multiprocessing)."""
    rng = np.random.default_rng(job["seed"])
    field = make_field(job["field"], job["strength"] * V, rng,
                       job.get("direction", 90.0))
    cfg = Config(planner=job["planner"],
                 snr_1km_db=job["snr"],
                 lam0=job.get("lam0", 2.0),
                 replan_interval=job.get("replan", 60.0))
    r = run(cfg, field, BearingErrorModel(), rng)
    return {
        **job, "success": int(r.success),
        "reached": int(r.reached),
        "time": r.time,
        "final_error": r.final_error,
        "final_sigma": r.final_sigma,
        "replans": r.n_replans,
        "plan_time": r.plan_time_s
    }


def run_jobs(jobs, workers):
    with Pool(workers) as pool:
        out = []
        for k, row in enumerate(
                pool.imap_unordered(one_run, jobs, chunksize=1), 1):
            out.append(row)
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} runs")
    return out


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


INT_COLS = ("seed", "success", "reached", "replans")
FLOAT_COLS = ("strength", "snr", "lam0", "replan", "direction", "time",
              "final_error", "final_sigma", "plan_time")


def read_csv(path):
    """Read a results CSV back with the same types one_run() returns."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in INT_COLS:
            if k in r:
                r[k] = int(float(r[k]))
        for k in FLOAT_COLS:
            if k in r and r[k] != "":
                r[k] = float(r[k])
    return rows


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0


MAIN_SNRS = [0.0, 5.0]
# "none" (no current) is a control: it shows what each planner does
# without currents pushing it sideways.
MAIN_FLOWS = [("none", 0.0)] + list(
    itertools.product(["uniform", "tide"], [0.3, 0.9]))


def main_comparison(seeds, workers):
    jobs = [
        dict(field=f, strength=s, snr=n, planner=p,
             seed=k) for (f, s), n, p, k in itertools.product(
                 MAIN_FLOWS, MAIN_SNRS, PLANNERS, range(seeds))
    ]
    print(f"Main comparison: {len(jobs)} runs")
    rows = run_jobs(jobs, workers)
    write_csv(rows, RES / "main_comparison.csv")
    summary = summarize_main(rows)
    write_csv(summary, RES / "summary.csv")
    plot_main_comparison(summary)
    return summary


def summarize_main(rows):
    """Mean/CI per condition and planner (one row per bar in the figure)."""
    summary = []
    conds = [(f, s, n)
             for (f, s), n in itertools.product(MAIN_FLOWS, MAIN_SNRS)]
    for f, s, n in conds:
        for p in PLANNERS:
            sel = [
                r for r in rows if (r["field"], r["strength"], r["snr"],
                                    r["planner"]) == (f, s, n, p)
            ]
            summary.append(
                dict(field=f,
                     strength=s,
                     snr_1km_db=n,
                     planner=p,
                     runs=len(sel),
                     success_rate=np.mean([r["success"] for r in sel]),
                     time_mean=np.mean([r["time"] for r in sel]),
                     time_ci95=ci95([r["time"] for r in sel]),
                     error_mean=np.mean([r["final_error"] for r in sel]),
                     error_median=np.median([r["final_error"] for r in sel]),
                     plan_time_per_replan=np.sum([r["plan_time"]
                                                  for r in sel]) /
                     max(1, np.sum([r["replans"] for r in sel]))))
    return summary


def plot_main_comparison(summary):
    seeds = summary[0]["runs"]
    conds = [(f, s, n)
             for (f, s), n in itertools.product(MAIN_FLOWS, MAIN_SNRS)]
    names = {"none": "No current", "uniform": "Uniform", "tide": "Tide"}
    labels = [f"{names[f]}\n{s:.1f}V, {n:+.0f} dB" for f, s, n in conds]
    x = np.arange(len(conds))
    wbar = 0.27
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for k, p in enumerate(PLANNERS):
        sel = [r for r in summary if r["planner"] == p]
        off = (k - 1) * wbar
        axes[0].bar(x + off, [r["success_rate"] * 100 for r in sel],
                    wbar,
                    color=COLORS[p],
                    label=PLANNERS[p])
        axes[1].bar(x + off, [r["time_mean"] for r in sel],
                    wbar,
                    yerr=[r["time_ci95"] for r in sel],
                    color=COLORS[p],
                    capsize=2)
        axes[2].bar(x + off, [r["error_mean"] for r in sel],
                    wbar,
                    color=COLORS[p])
    axes[0].set(
        ylabel="Success rate (%)",
        ylim=(0, 105),
        title=f"{seeds} runs per bar; success = dock error < 15 m at handoff")
    handles, labs = axes[0].get_legend_handles_labels()
    axes[1].set(ylabel="Time to handoff (s)")
    axes[2].set(ylabel="Mean dock error\nat handoff (m)", yscale="log")
    axes[2].set_xticks(x, labels, fontsize=8)
    axes[2].set_xlabel(
        "Current field, peak current (fraction of vehicle speed), SNR at 1 km")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles,
               labs,
               loc="upper center",
               ncol=3,
               fontsize=9,
               frameon=False)
    fig.savefig(FIG / "main_comparison.png", dpi=150)
    plt.close(fig)


def lambda_sweep(seeds, workers):
    lams = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    fields = ["uniform", "tide"]
    jobs = [
        dict(field=f,
             strength=0.9,
             snr=5.0,
             planner="info" if l > 0 else "flow",
             lam0=l,
             seed=k)
        for f, l, k in itertools.product(fields, lams, range(seeds))
    ]
    print(f"Lambda sweep: {len(jobs)} runs")
    rows = run_jobs(jobs, workers)
    write_csv(rows, RES / "lambda_sweep.csv")
    plot_lambda_sweep(rows)


def plot_lambda_sweep(rows):
    lams = sorted({r["lam0"] for r in rows})
    fields = ["uniform", "tide"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for f, marker in zip(fields, ["o", "s"]):
        t, fail = [], []
        for l in lams:
            sel = [r for r in rows if r["field"] == f and r["lam0"] == l]
            t.append(np.mean([r["time"] for r in sel]))
            fail.append(100 * (1 - np.mean([r["success"] for r in sel])))
        ax.plot(t,
                fail,
                marker=marker,
                label="Uniform cross-current"
                if f == "uniform" else "Reversing tide")
        for idx, (l, ti, fi) in enumerate(zip(lams, t, fail)):
            ax.annotate(f"{l:g}", (ti, fi),
                        textcoords="offset points",
                        xytext=(5, 6 if idx % 2 == 0 else -12),
                        fontsize=8)
    ax.set(
        xlabel="Mean time to handoff (s)",
        ylabel="Failure rate (%)",
        title=
        "Trade-off as the information weight increases\n(labels: initial weight; 0 = flow-aware A*)"
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "lambda_sweep.png", dpi=150)
    plt.close(fig)


def replan_sweep(seeds, workers, field="tide", strength=0.9):
    """Effect of the replanning interval. The tide run writes replan_sweep.*;
    any other field writes replan_sweep_<field>.* so earlier results are kept."""
    suffix = "" if field == "tide" else f"_{field}"
    label = "no current" if field == "none" else f"{field}, {strength:.1f}V"
    intervals = [30.0, 60.0, 120.0, 300.0]
    jobs = [
        dict(field=field,
             strength=strength,
             snr=5.0,
             planner="info",
             replan=iv,
             seed=k) for iv, k in itertools.product(intervals, range(seeds))
    ]
    print(f"Replan sweep: {len(jobs)} runs")
    rows = run_jobs(jobs, workers)
    write_csv(rows, RES / f"replan_sweep{suffix}.csv")
    plot_replan_sweep(rows, field, strength)


def plot_replan_sweep(rows, field, strength):
    suffix = "" if field == "tide" else f"_{field}"
    label = "no current" if field == "none" else f"{field}, {strength:.1f}V"
    intervals = sorted({r["replan"] for r in rows})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    succ = [
        100 * np.mean([r["success"] for r in rows if r["replan"] == iv])
        for iv in intervals
    ]
    err = [
        np.mean([r["final_error"] for r in rows if r["replan"] == iv])
        for iv in intervals
    ]
    a1.plot(intervals, succ, "o-")
    a1.set(xlabel="Replanning interval (s)",
           ylabel="Success rate (%)",
           ylim=(0, 105))
    a2.plot(intervals, err, "o-")
    tm = [
        np.mean([r["time"] for r in rows if r["replan"] == iv])
        for iv in intervals
    ]
    a2.set(xlabel="Replanning interval (s)", ylabel="Mean dock error (m)")
    a3 = a2.twinx()
    a3.plot(intervals, tm, "s--", color="gray")
    a3.set_ylabel("Mean time to handoff (s)", color="gray")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.suptitle(
        f"Information-aware A*: effect of replanning interval ({label}, +5 dB)"
    )
    fig.tight_layout()
    fig.savefig(FIG / f"replan_sweep{suffix}.png", dpi=150)
    plt.close(fig)


def example_trajectories():
    """One scenario, all three planners, same seed (same prior error and noise draws)."""
    seed = 2
    fig, ax = plt.subplots(figsize=(7, 6))
    for p in PLANNERS:
        rng = np.random.default_rng(seed)
        field = make_field("uniform", 0.9 * V, rng)
        r = run(Config(planner=p),
                field,
                BearingErrorModel(),
                rng,
                keep_trajectory=True)
        tr = np.array(r.trajectory)
        es = np.array(r.estimates)
        ax.plot(
            tr[:, 0],
            tr[:, 1],
            color=COLORS[p],
            lw=2,
            label=f"{PLANNERS[p]}: {r.time:.0f} s, error {r.final_error:.1f} m"
        )
        ax.plot(es[-1, 1], es[-1, 2], "x", color=COLORS[p], ms=9, mew=2)
    rng = np.random.default_rng(seed)
    field = make_field("uniform", 0.9 * V, rng)
    gx, gy = np.meshgrid(np.linspace(250, 2750, 9), np.linspace(250, 2750, 9))
    u, v = np.vectorize(lambda a, b: field.velocity(a, b, 0)[0])(gx, gy), \
        np.vectorize(lambda a, b: field.velocity(a, b, 0)[1])(gx, gy)
    ax.quiver(gx, gy, u, v, color="#bbbbbb", width=0.003)
    cfg = Config()
    prior = np.array(cfg.dock_true) + np.random.default_rng(seed).normal(
        0, cfg.prior_sigma, 2)
    ax.plot(*cfg.dock_true, "k*", ms=16, label="True dock")
    ax.plot(*prior, "ko", mfc="none", ms=9, label="Initial dock estimate")
    ax.plot(*cfg.start, "ks", ms=8, label="Start")
    ax.set(
        xlim=(0, 3000),
        ylim=(0, 3000),
        xlabel="x (m)",
        ylabel="y (m)",
        aspect="equal",
        title="Uniform cross-current at 0.9V (arrows); x = final dock estimates"
    )
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "example_trajectories.png", dpi=150)
    plt.close(fig)


def ekf_parallax_demo():
    """Same number of bearings: driving straight in vs moving across the line of sight."""
    rng = np.random.default_rng(0)
    dock = np.array([1000.0, 0.0])
    sig = math.radians(2.0)
    paths = {
        "Straight toward the dock": [(-500 + 40 * k, 0.0) for k in range(30)],
        "Across the line of sight": [(0.0, -600 + 40 * k) for k in range(30)]
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (name, path), c in zip(paths.items(), ["#1f77b4", "#d62728"]):
        f = BearingEKF(dock + np.array([150.0, -120.0]),
                       np.diag([200.0**2, 200.0**2]))
        for p in path:
            b = math.atan2(dock[1] - p[1], dock[0] - p[0]) + rng.normal(0, sig)
            f.update(p, b, sig)
        path = np.array(path)
        ax.plot(path[:, 0],
                path[:, 1],
                color=c,
                lw=2,
                label=f"{name}: error {np.linalg.norm(f.d - dock):.0f} m")
        w, Vec = np.linalg.eigh(f.P)
        ang = np.linspace(0, 2 * np.pi, 100)
        ell = (Vec @ np.diag(2 * np.sqrt(w)) @ np.vstack(
            [np.cos(ang), np.sin(ang)])).T + f.d
        ax.plot(ell[:, 0], ell[:, 1], color=c, ls="--")
        ax.plot(*f.d, "x", color=c, ms=9, mew=2)
    ax.plot(*dock, "k*", ms=14, label="Dock")
    ax.set(
        aspect="equal",
        xlabel="x (m)",
        ylabel="y (m)",
        title="30 bearings each (2 deg noise): estimate (x) and 2-sigma ellipse"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "ekf_parallax_demo.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-sweeps", action="store_true")
    ap.add_argument(
        "--only-replan",
        choices=["tide", "none", "uniform"],
        help="run only the replanning sweep in this field, then stop")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    if args.only_replan:
        replan_sweep(args.seeds,
                     args.workers,
                     field=args.only_replan,
                     strength=0.0 if args.only_replan == "none" else 0.9)
        rows = list(
            csv.DictReader(
                open(RES / ("replan_sweep.csv" if args.only_replan == "tide"
                            else f"replan_sweep_{args.only_replan}.csv"))))
        for iv in sorted({float(r["replan"]) for r in rows}):
            sel = [r for r in rows if float(r["replan"]) == iv]
            print(
                f"  replan {iv:5.0f} s: success {100 * np.mean([float(r['success']) for r in sel]):5.1f}%  "
                f"median error {np.median([float(r['final_error']) for r in sel]):6.1f} m  "
                f"median time {np.median([float(r['time']) for r in sel]):6.0f} s"
            )
        sys.exit(0)

    ekf_parallax_demo()
    example_trajectories()
    summary = main_comparison(args.seeds, args.workers)
    if not args.skip_sweeps:
        lambda_sweep(args.seeds, args.workers)
        replan_sweep(args.seeds, args.workers)

    print("\nSummary (success rate, mean time, mean error):")
    for r in summary:
        print(
            f"  {r['field']:7s} {r['strength']:.1f}V {r['snr_1km_db']:+.0f} dB {r['planner']:7s}: "
            f"{r['success_rate'] * 100:5.1f}%  {r['time_mean']:6.0f} s  {r['error_mean']:7.1f} m"
        )
