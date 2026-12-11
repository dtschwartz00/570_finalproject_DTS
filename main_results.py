"""Reproduce every figure in the ME570 final paper, and print the numbers in its tables.

Run from the repository root:

    python main_results.py
        Fast (about a minute). Redraws all five paper figures from the saved
        simulation results in results/ and prints Tables 1-2 and the
        bias-check numbers.

    python main_results.py --rerun
        Reruns every simulation in the paper first (about 3,000 runs,
        1-2 hours with 4 worker processes), then does the above.
        Overwrites the CSV files in results/.

    python main_results.py --rerun --wav PATH/TO/MARS_20230131_235410.wav
        Also rebuilds the bearing-error model (results/bearing_error_model.json)
        from the MBARI recording before the simulations. See readme.md for
        how to download the recording.

Figures written to figures/ (as they appear in the paper):
    ekf_parallax_demo.png      Fig. 1  why sideways motion is needed to learn range
    main_comparison.png        Fig. 2  success, time and error for all planners/conditions
    lambda_sweep.png           Fig. 3  travel time vs failure rate as the information weight grows
    replan_sweep_none.png      Fig. 4  effect of the replanning interval (no current)
    example_trajectories.png   Fig. 5  the three planners in one strong cross-current
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no plot windows

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import check_bias  # noqa: E402
import run_experiments as rx  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "figures"

# Saved results each figure / table is drawn from.
NEEDED = {
    "bearing_error_model.json": "error model from the DSP pipeline (all simulations)",
    "main_comparison.csv": "Fig. 2 and Table 1",
    "lambda_sweep.csv": "Fig. 3",
    "replan_sweep_none.csv": "Fig. 4",
    "replan_sweep.csv": "strong-tide replanning numbers in Sec. VI-E",
    "bias_fresh_seeds.csv": "unseen-seed replication in Sec. VI-A",
    "bias_directions.csv": "Table 2",
}


def run_script(args):
    """Run one of the experiment scripts with the same Python, stop on failure."""
    cmd = [sys.executable] + [str(a) for a in args]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def rerun(seeds, workers, wav):
    t0 = time.time()
    if wav:
        run_script([ROOT / "notebooks" / "dsp_pipeline.py", wav])
    elif not (RES / "bearing_error_model.json").exists():
        sys.exit("results/bearing_error_model.json is missing: pass --wav "
                 "PATH/TO/MARS_20230131_235410.wav to build it (see readme.md).")
    exp = ROOT / "notebooks" / "run_experiments.py"
    common = ["--seeds", seeds, "--workers", workers]
    run_script([exp] + common)                           # main comparison, lambda sweep, tide replan sweep
    run_script([exp, "--only-replan", "none"] + common)  # no-current replan sweep (Fig. 4)
    run_script([ROOT / "notebooks" / "check_bias.py",
                "--fresh-seeds", "--directions"] + common)  # unseen seeds + Table 2
    print(f"\nAll simulations finished in {(time.time() - t0) / 60:.1f} min.")


def redraw():
    missing = [name for name in NEEDED if not (RES / name).exists()]
    if missing:
        print("Missing saved results (run with --rerun to create them):")
        for name in missing:
            print(f"  results/{name}  ({NEEDED[name]})")
        sys.exit(1)
    FIG.mkdir(exist_ok=True)

    print("Fig. 1: EKF parallax demo (computed, a few seconds)")
    rx.ekf_parallax_demo()

    print("Fig. 2: main comparison (from results/main_comparison.csv)")
    rx.plot_main_comparison(rx.summarize_main(rx.read_csv(RES / "main_comparison.csv")))

    print("Fig. 3: information-weight sweep (from results/lambda_sweep.csv)")
    rx.plot_lambda_sweep(rx.read_csv(RES / "lambda_sweep.csv"))

    print("Fig. 4: replanning interval, no current (from results/replan_sweep_none.csv)")
    rx.plot_replan_sweep(rx.read_csv(RES / "replan_sweep_none.csv"), "none", 0.0)
    # Same plot for the strong tide (mentioned in the text, not shown in the paper).
    rx.plot_replan_sweep(rx.read_csv(RES / "replan_sweep.csv"), "tide", 0.9)

    print("Fig. 5: example trajectories (computed: 3 simulations, under a minute)")
    rx.example_trajectories()

    # Numbers in the tables and text.
    main_rows = check_bias.load(RES / "main_comparison.csv")
    check_bias.success_table(main_rows, "Table 1: main comparison, seeds 0-19")
    check_bias.median_table(main_rows, "Table 1")
    check_bias.threshold_table(main_rows)

    dir_rows = check_bias.load(RES / "bias_directions.csv")
    check_bias.success_table(dir_rows, "Table 2: uniform current in other directions")
    check_bias.median_table(dir_rows, "Table 2")

    fresh_rows = check_bias.load(RES / "bias_fresh_seeds.csv")
    check_bias.success_table(fresh_rows, "Replication on unseen seeds 1000-1019")

    for name, field in (("replan_sweep_none.csv", "no current"),
                        ("replan_sweep.csv", "tide 0.9V")):
        rows = rx.read_csv(RES / name)
        print(f"\n=== Replanning interval, {field}, +5 dB ===")
        for iv in sorted({r["replan"] for r in rows}):
            sel = [r for r in rows if r["replan"] == iv]
            succ = 100 * sum(r["success"] for r in sel) / len(sel)
            err = sorted(r["final_error"] for r in sel)
            tim = sorted(r["time"] for r in sel)
            med = lambda v: (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2  # noqa: E731
            print(f"  every {iv:3.0f} s: success {succ:5.1f}%  median error "
                  f"{med(err):5.1f} m  median time {med(tim):5.0f} s")

    print("\nFigures written to figures/:")
    for name in ("ekf_parallax_demo", "main_comparison", "lambda_sweep",
                 "replan_sweep_none", "example_trajectories"):
        print(f"  {name}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rerun", action="store_true",
                    help="rerun all simulations before plotting (1-2 hours)")
    ap.add_argument("--wav", help="MBARI recording; with --rerun, also rebuild the bearing-error model")
    ap.add_argument("--seeds", type=int, default=20, help="trials per condition for --rerun (paper: 20)")
    ap.add_argument("--workers", type=int, default=4, help="parallel processes for --rerun")
    args = ap.parse_args()
    if args.wav and not args.rerun:
        ap.error("--wav only applies together with --rerun")
    if args.rerun:
        rerun(args.seeds, args.workers, args.wav)
    redraw()


if __name__ == "__main__":
    main()
