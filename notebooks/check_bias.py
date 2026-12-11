"""Checks for bias in the ME570 experiments.

Usage (from the repo root):
    python notebooks/check_bias.py                  # analysis of existing results only (seconds)
    python notebooks/check_bias.py --fresh-seeds    # + replicate on unseen seeds (~30-45 min)
    python notebooks/check_bias.py --directions     # + currents in other directions (~20-30 min)

Checks:
 1. Statistical uncertainty: 95% Wilson intervals on every success rate, and
    which planner differences are larger than that noise.
 2. Success threshold: is the ranking the same at 5, 10, 15, 20 and 30 m?
 3. Tuning bias (--fresh-seeds): the information planner was tuned while
    looking at seeds 0-9, which overlap the main comparison (seeds 0-19).
    This reruns every condition on seeds 1000+ that were never looked at.
 4. Current direction (--directions): the main comparison only uses currents
    flowing across the approach (90 deg). This tests 0 deg (along the
    approach, toward the dock), 45 deg, and 180 deg (against the approach).

Outputs: results/bias_*.csv and printed tables. Never overwrites the main results.
"""

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))
from run_experiments import PLANNERS, run_jobs, write_csv  # noqa: E402

RES = ROOT / "results"
SHORT = {"pursuit": "pursuit", "flow": "flow", "info": "ours"}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a success proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("strength", "snr", "time", "final_error"):
            r[k] = float(r[k])
        for k in ("success", "reached", "seed"):
            r[k] = int(float(r[k]))
        r["direction"] = float(r.get("direction") or 90.0)
    return rows


def conditions(rows):
    seen = []
    for r in rows:
        key = (r["field"], r["strength"], r["snr"], r["direction"])
        if key not in seen:
            seen.append(key)
    return seen


def label(key):
    f, s, n, d = key
    base = f"{f:7s} {s:.1f}V {n:+.0f}dB"
    return base if d == 90.0 else f"{base} dir {d:.0f}"


def success_table(rows, title, threshold=15.0):
    """Success with 95% intervals; flags where ours is clearly better/worse."""
    print(f"\n=== {title} (success = reached and error < {threshold:g} m) ===")
    print(f"{'condition':28s}" + "".join(f"{SHORT[p]:>22s}" for p in PLANNERS) + "   ours vs best baseline")
    for key in conditions(rows):
        cells, ci = [], {}
        for p in PLANNERS:
            sel = [r for r in rows if (r["field"], r["strength"], r["snr"], r["direction"]) == key
                   and r["planner"] == p]
            k = sum(r["reached"] and r["final_error"] < threshold for r in sel)
            lo, hi = wilson(k, len(sel))
            ci[p] = (k / max(len(sel), 1), lo, hi)
            cells.append(f"{100 * k / max(len(sel), 1):5.0f}% [{100 * lo:3.0f}-{100 * hi:3.0f}]")
        best = max(("pursuit", "flow"), key=lambda p: ci[p][0])
        if ci["info"][1] > ci[best][2]:
            verdict = f"better than {SHORT[best]}"
        elif ci["info"][2] < ci[best][1]:
            verdict = f"WORSE than {SHORT[best]}"
        else:
            verdict = "no clear difference"
        print(f"{label(key):28s}" + "".join(f"{c:>22s}" for c in cells) + f"   {verdict}")


def threshold_table(rows):
    print("\n=== Success rate (%) at different thresholds, pooled over all conditions ===")
    ths = [5.0, 10.0, 15.0, 20.0, 30.0]
    print(f"{'planner':10s}" + "".join(f"{t:>8.0f} m" for t in ths))
    for p in PLANNERS:
        sel = [r for r in rows if r["planner"] == p]
        vals = [100 * np.mean([r["reached"] and r["final_error"] < t for r in sel]) for t in ths]
        print(f"{SHORT[p]:10s}" + "".join(f"{v:9.1f}%" for v in vals))
    print("\nWorst condition for each planner (lowest success) at each threshold:")
    for t in ths:
        worst = {}
        for p in PLANNERS:
            rates = []
            for key in conditions(rows):
                sel = [r for r in rows if (r["field"], r["strength"], r["snr"], r["direction"]) == key
                       and r["planner"] == p]
                rates.append(100 * np.mean([r["reached"] and r["final_error"] < t for r in sel]))
            worst[p] = min(rates)
        print(f"  {t:4.0f} m: " + ", ".join(f"{SHORT[p]} {worst[p]:.0f}%" for p in PLANNERS))


def median_table(rows, title):
    print(f"\n=== {title}: median dock error (m) / median time (s) ===")
    print(f"{'condition':28s}" + "".join(f"{SHORT[p]:>18s}" for p in PLANNERS))
    for key in conditions(rows):
        cells = []
        for p in PLANNERS:
            sel = [r for r in rows if (r["field"], r["strength"], r["snr"], r["direction"]) == key
                   and r["planner"] == p]
            cells.append(f"{np.median([r['final_error'] for r in sel]):6.1f} / {np.median([r['time'] for r in sel]):5.0f}")
        print(f"{label(key):28s}" + "".join(f"{c:>18s}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh-seeds", action="store_true")
    ap.add_argument("--directions", action="store_true")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    main_rows = load(RES / "main_comparison.csv")
    success_table(main_rows, "Main comparison (seeds 0-19)")
    threshold_table(main_rows)
    median_table(main_rows, "Main comparison")

    if args.fresh_seeds:
        flows = [("none", 0.0)] + list(itertools.product(["uniform", "tide"], [0.3, 0.9]))
        jobs = [dict(field=f, strength=s, snr=n, planner=p, seed=1000 + k)
                for (f, s), n, p, k in itertools.product(flows, [0.0, 5.0], PLANNERS, range(args.seeds))]
        print(f"\nFresh seeds: {len(jobs)} runs on seeds 1000-{999 + args.seeds}")
        rows = run_jobs(jobs, args.workers)
        write_csv(rows, RES / "bias_fresh_seeds.csv")
        rows = load(RES / "bias_fresh_seeds.csv")
        success_table(rows, "Fresh seeds (never used for tuning)")
        median_table(rows, "Fresh seeds")

    if args.directions:
        jobs = [dict(field="uniform", strength=s, snr=5.0, planner=p, seed=2000 + k, direction=d)
                for s, d, p, k in itertools.product([0.3, 0.6], [0.0, 45.0, 180.0], PLANNERS, range(args.seeds))]
        print(f"\nCurrent directions: {len(jobs)} runs")
        rows = run_jobs(jobs, args.workers)
        write_csv(rows, RES / "bias_directions.csv")
        rows = load(RES / "bias_directions.csv")
        success_table(rows, "Uniform current in other directions (0 = toward the dock, 180 = against)")
        median_table(rows, "Other directions")


if __name__ == "__main__":
    main()
