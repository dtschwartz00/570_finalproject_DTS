# Planning to Localize: Information-Aware Time-Dependent A* for AUV Homing

ME570 final project (Boston University, Fall 2026). A small AUV homes to a dock using bearings-only measurements from a two-hydrophone array while time-varying currents dictate the cost of the sideways maneuvers needed to resolve range. The planner runs time-dependent A* with an edge cost balancing travel time against bearing information, driven by a noise model built from simulated pings injected into MBARI ocean recordings.

## Setup & Requirements

- **Python:** 3.10+ (built on 3.14 on Windows; tested on 3.13 on Linux)
- **Dependencies:** `numpy`, `scipy`, `matplotlib`, `soundfile` (listed in `requirements.txt`)

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Producing the figures

```bash
python main_results.py
```

This takes under a minute. It writes the five figures in the paper to `figures/` and prints the
numbers in Tables 1 and 2 and in the text (success rates with 95% Wilson intervals, median errors
and times, the unseen-seed replication, and the replanning-interval results).

| Paper | File in `figures/` | Drawn from |
| --- | --- | --- |
| Fig. 1 | `ekf_parallax_demo.png` | computed directly (fixed random seed) |
| Fig. 2 | `main_comparison.png` | `results/main_comparison.csv` |
| Fig. 3 | `lambda_sweep.png` | `results/lambda_sweep.csv` |
| Fig. 4 | `replan_sweep_none.png` | `results/replan_sweep_none.csv` |
| Fig. 5 | `example_trajectories.png` | computed directly (3 simulations, fixed seed) |
| Table 1 | printed | `results/main_comparison.csv` |
| Table 2 | printed | `results/bias_directions.csv` |

By default the script redraws the figures from the saved simulation results in `results/`,
because rerunning all of the simulations takes 1–2 hours. To rerun everything from scratch:

```bash
python main_results.py --rerun                 # all simulations, then the figures (1-2 h)
python main_results.py --rerun --workers 8     # use more CPU cores
python main_results.py --rerun --seeds 3       # quick check with 3 trials per condition
```

`--rerun` overwrites the CSV files in `results/`. Every run uses a fixed random seed, so a full
rerun with the default 20 seeds reproduces the saved results. Fonts may differ slightly between
operating systems.

## Bearing-error model and the MBARI recording

All simulations read `results/bearing_error_model.json`: the bearing error (RMS and outlier rate)
versus SNR, measured by injecting simulated 30 kHz pings into real ocean noise and running the
signal-processing chain in `dsp/`. The file is included, so the steps below are only needed to
rebuild it.

The noise comes from MBARI's Pacific Sound archive (256 kHz hydrophone on the MARS cabled
observatory, about 900 m deep in Monterey Bay), which is public on AWS:
https://registry.opendata.aws/pacific-sound/. The recording used is
`MARS_20230131_235410.wav` (about 460 MB, so it is not included). With the AWS command-line
tool (`pip install awscli`), no account needed:

```bash
aws s3 ls s3://pacific-sound-256khz-2023/01/ --no-sign-request      # list January 2023
aws s3 cp s3://pacific-sound-256khz-2023/01/MARS_20230131_235410.wav . --no-sign-request
```

Then rebuild the error model and rerun everything:

```bash
python main_results.py --rerun --wav PATH/TO/MARS_20230131_235410.wav
```

The signal-processing figures (spectrogram, filter response, correlation comparison, bearing
error vs. SNR) are for the companion EC516 report and are not in the ME570 paper. They can be
made on their own with `python notebooks/dsp_pipeline.py PATH/TO/RECORDING.wav`.

## Repository layout

```
main_results.py           reproduces all paper figures and table numbers (start here)
requirements.txt          Python dependencies
dsp/                      signal processing: ping model, fractional delay, Kaiser FIR bandpass,
                          time gating, cross-correlation and GCC-PHAT delay estimation, noise loading
planning/                 current fields, crabbing kinematics, bearing-only EKF,
                          time-dependent A* with the information-weighted edge cost
                          (planning/README.md has design notes)
sim/                      closed-loop homing simulation and the sonar/bearing-error model
notebooks/
  run_experiments.py      main comparison, lambda sweep, replanning sweeps, example figures
  check_bias.py           Wilson intervals, unseen seeds, other current directions, thresholds
  dsp_pipeline.py         builds the bearing-error model from a recording (EC516 figures)
  check_bearing.py        noise-free sanity check of the bearing estimator
  make_test_noise.py      synthetic noise for testing only (never used for results)
results/                  saved simulation results (CSV) and the bearing-error model (JSON)
figures/                  output figures
```
