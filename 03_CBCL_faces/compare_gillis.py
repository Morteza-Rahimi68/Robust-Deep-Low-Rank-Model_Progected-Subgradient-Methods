"""Four RDMF PSGA strategies versus cyclic weighted-median L1 coordinate descent.

Run: py compare_gillis.py
All methods run under the same optimization-time budget (75 s), with clean RMSE
reported at 25 s, 50 s, and 75 s. The two plots show objective and clean-image
relative recovery error versus optimization time.
Each plot and each face-image row goes into an individual PDF.
"""

from pathlib import Path
from datetime import datetime
import csv
import numpy as np

from face_data import load_cbcl_faces
from initialization import initialize_factors, initialize_random_near_svd
from objective import reconstruct_matrix, compute_tuple_norm
from optimizer import projected_subgradient_method
from step_sizes import get_step_size
from gillis_cd import gillis_cd
from figures_cbcl import save_curve, save_faces


# ---------------------- Change parameters here ----------------------
PROJECT = Path(__file__).resolve().parent
FACE_FOLDER = PROJECT / "data" / "face"
RESULTS_FOLDER = PROJECT / "results"
N_FACES = 500
CORRUPTION = 0.10
SEED = 42

DEPTH = 3
RANK = 50
REG_LAMBDA = 0.1
TIME_LIMIT_SECONDS = 90
REPORT_TIMES = (30, 60, 90)

INIT_METHOD = "random"    # "svd" or "random"
INIT_ERROR = 0.5          # random relative factor-space distance to SVD reference
INIT_SEED = 123

METHODS = ["Pol", "Log", "Log-Lin", "Geo"]
ALPHA_0 = {"Pol": 3.0, "Log": 1.25, "Log-Lin": 30.0, "Geo": 0.75}
K_0 = 2
Q = 0.999
PRINT_EVERY = 1000
N_DISPLAY = 10

# Comparing different optimization algorithms is most meaningful versus time:
PLOT_X_AXIS = "time"      # "time" or "iteration"

# Plotting only: these switches do NOT change the algorithms or CSV histories.
PLOT_LOG_Y = True         # True: logarithmic y-axis; False: ordinary axis
PLOT_BEST_SO_FAR = True   # True: running minimum; False: actual values
PLOT_FROM_ITERATION = 0   # 0: show all; 5: hide first 5 PSGA iterations/CD sweeps
# -------------------------------------------------------------------


def rmse(X, Y):
    return float(np.sqrt(np.mean((X - Y) ** 2)))


def observed_re(X, observed):
    return float(np.linalg.norm(X - observed, "fro") / np.linalg.norm(observed, "fro"))


def value_at_time(times, values, target_seconds):
    """Return value at the last completed iterate with optimization_time <= target_seconds."""
    t = np.asarray(times, dtype=float)
    v = np.asarray(values, dtype=float)
    idx = int(np.searchsorted(t, target_seconds, side="right")) - 1
    idx = max(0, min(idx, len(v) - 1))
    return float(v[idx])


def checkpoint_rmses(history, report_times=REPORT_TIMES):
    """Extract clean RMSE at each requested optimization-time checkpoint."""
    return [value_at_time(history["optimization_time"], history["rmse"], t)
            for t in report_times]


def starting_factors(observed):
    W_svd = initialize_factors(observed, depth=DEPTH, rank=RANK)
    if INIT_METHOD.lower() == "svd":
        W0 = [A.copy() for A in W_svd]
    elif INIT_METHOD.lower() == "random":
        W0 = initialize_random_near_svd(
            observed, depth=DEPTH, rank=RANK,
            error=INIT_ERROR, seed=INIT_SEED, W_reference=W_svd
        )
    else:
        raise ValueError("INIT_METHOD must be 'svd' or 'random'")
    diff = [A - B for A, B in zip(W0, W_svd)]
    e_factor = compute_tuple_norm(diff) / compute_tuple_norm(W_svd)
    e_product = np.linalg.norm(reconstruct_matrix(W0) - reconstruct_matrix(W_svd), "fro")
    e_product /= np.linalg.norm(reconstruct_matrix(W_svd), "fro")
    print(f"Initialization: {INIT_METHOD}; factor distance={e_factor:.6f}; "
          f"product deviation={e_product:.6f} (relative to SVD)")
    return W0


def main():
    observed, clean, shape = load_cbcl_faces(
        FACE_FOLDER, n_faces=N_FACES, corruption=CORRUPTION, seed=SEED
    )
    W0 = starting_factors(observed)
    X0 = reconstruct_matrix(W0)
    print(f"Dataset: {observed.shape}; corrupted RMSE={rmse(observed, clean):.6f}; "
          f"initial RMSE={rmse(X0, clean):.6f}")

    # Common initial reconstructed matrix, even in random-initialization mode.
    # The two-factor decomposition differs, but the initial product is identical.
    U0 = W0[-1].copy()
    for A in reversed(W0[1:-1]):
        U0 = U0 @ A
    V0 = W0[0].copy()
    assert np.allclose(U0 @ V0, X0)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RESULTS_FOLDER / (
        f"CD_vs_PSGA_N{DEPTH}_r{RANK}_{INIT_METHOD}_{int(TIME_LIMIT_SECONDS)}s_{stamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    curves_objective = {}
    curves_recovery = {}
    faces = {"Clean": clean, "Corrupted": observed,
             "Initial " + INIT_METHOD.upper(): X0}
    rows = []

    if PLOT_X_AXIS not in {"time", "iteration"}:
        raise ValueError("PLOT_X_AXIS must be 'time' or 'iteration'")
    xlabel = "Optimization time (s)" if PLOT_X_AXIS == "time" else "Iteration / CD sweep"

    for method in METHODS:
        print(f"\nPSGA {method}: alpha_0={ALPHA_0[method]:g}, "
              f"first step={get_step_size(method, 0, ALPHA_0[method], K_0, Q):.6g}, "
              f"budget={TIME_LIMIT_SECONDS:g}s")
        Wfinal, Wbest, hist = projected_subgradient_method(
            X_observed=observed, W_0=W0, reg_lambda=REG_LAMBDA,
            step_method=method, alpha_0=ALPHA_0[method],
            max_iter=None, max_seconds=TIME_LIMIT_SECONDS,
            k_0=K_0, q=Q,
            nonnegative=False, radius=None, print_every=PRINT_EVERY,
            X_clean=clean,
        )
        rec = reconstruct_matrix(Wfinal)
        axis = hist["optimization_time"] if PLOT_X_AXIS == "time" else hist["iteration"]
        curves_objective[method] = (axis, hist["loss"])
        curves_recovery[method] = (axis, hist["re"])
        faces[method] = rec
        with (output / f"history_{method}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["iteration", "objective", "l1_fidelity", "observed_re",
                             "clean_rmse", "clean_re", "optimization_seconds"])
            for i, k in enumerate(hist["iteration"]):
                writer.writerow([k, hist["loss"][i], hist["fidelity"][i],
                                 hist["observed_re"][i], hist["rmse"][i],
                                 hist["re"][i], hist["optimization_time"][i]])

        ckpt = checkpoint_rmses(hist)
        n_steps = hist["iteration"][-1]
        rows.append([
            "PSGA " + method, n_steps, *ckpt,
            hist["loss"][-1], hist["fidelity"][-1],
            observed_re(rec, observed), rmse(rec, clean),
            hist["optimization_seconds"],
        ])
        ckpt_str = " | ".join(f"RMSE@{t:g}s={val:.6f}" for t, val in zip(REPORT_TIMES, ckpt))
        print(f"  iters={n_steps} | {ckpt_str} | "
              f"f={hist['loss'][-1]:.5f} | opt time={hist['optimization_seconds']:.2f} s")

    print(f"\nRunning cyclic CD (budget={TIME_LIMIT_SECONDS:g}s):")
    U, V, cd = gillis_cd(
        observed, U0, V0,
        max_sweeps=None, max_seconds=TIME_LIMIT_SECONDS,
        X_clean=clean, print_every=10,
    )
    rec_cd = U @ V
    axis_cd = cd["optimization_time"] if PLOT_X_AXIS == "time" else cd["sweep"]
    # The CD product admits a balanced depth-N lift with zero regularizer.
    # Thus CD fidelity is the RDMF objective of that balanced representation.
    curves_objective["CD"] = (axis_cd, cd["fidelity"])
    curves_recovery["CD"] = (axis_cd, cd["re"])
    faces["CD"] = rec_cd
    with (output / "history_CD.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sweep", "balanced_lift_objective", "observed_re",
                         "clean_rmse", "clean_re", "optimization_seconds"])
        for i, sweep in enumerate(cd["sweep"]):
            writer.writerow([sweep, cd["fidelity"][i], cd["observed_re"][i],
                             cd["rmse"][i], cd["re"][i], cd["optimization_time"][i]])

    ckpt_cd = checkpoint_rmses(cd)
    n_sweeps = cd["sweep"][-1]
    rows.append([
        "CD", n_sweeps, *ckpt_cd,
        cd["fidelity"][-1], cd["fidelity"][-1],
        observed_re(rec_cd, observed), rmse(rec_cd, clean),
        cd["optimization_seconds"],
    ])
    ckpt_cd_str = " | ".join(f"RMSE@{t:g}s={val:.6f}" for t, val in zip(REPORT_TIMES, ckpt_cd))
    print(f"  sweeps={n_sweeps} | {ckpt_cd_str} | "
          f"L1={cd['fidelity'][-1]:.5f} | opt time={cd['optimization_seconds']:.2f} s")

    rmse_fields = [f"rmse_{int(t)}s" for t in REPORT_TIMES]
    fields = ["method", "iterations_or_sweeps", *rmse_fields,
              "f_objective", "l1_fidelity", "observed_re",
              "final_clean_rmse", "optimization_seconds"]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)
    with (output / "parameters.txt").open("w", encoding="utf-8") as file:
        for key in ("N_FACES", "CORRUPTION", "SEED", "DEPTH", "RANK", "REG_LAMBDA",
                    "TIME_LIMIT_SECONDS", "REPORT_TIMES", "INIT_METHOD", "INIT_ERROR",
                    "INIT_SEED", "METHODS", "ALPHA_0", "K_0", "Q", "PLOT_X_AXIS",
                    "PLOT_LOG_Y", "PLOT_BEST_SO_FAR", "PLOT_FROM_ITERATION"):
            file.write(f"{key} = {globals()[key]}\n")
        file.write("CD f value = L1 fidelity of the balanced depth-N lift; regularizer is zero.\n")

    objective_label = (r"Best objective value"
                       if PLOT_BEST_SO_FAR else
                       r"Objective $f(W^k)$ (CD: balanced lift)")
    error_label = (r"Best relative recovery error"
                   if PLOT_BEST_SO_FAR else
                   r"$\|X^k-X_{\mathrm{clean}}\|_F/\|X_{\mathrm{clean}}\|_F$")

    xlim = (0.0, TIME_LIMIT_SECONDS) if PLOT_X_AXIS == "time" else None
    xticks = [0.0, *REPORT_TIMES] if PLOT_X_AXIS == "time" else None

    save_curve(output, "objective.pdf", curves_objective,
               objective_label, xlabel=xlabel,
               first_iteration=PLOT_FROM_ITERATION,
               best_so_far=PLOT_BEST_SO_FAR, log_y=PLOT_LOG_Y,
               xlim=xlim, xticks=xticks)
    save_curve(output, "relative_recovery_error.pdf", curves_recovery,
               error_label, xlabel=xlabel,
               first_iteration=PLOT_FROM_ITERATION,
               best_so_far=PLOT_BEST_SO_FAR, log_y=PLOT_LOG_Y,
               xlim=xlim, xticks=xticks)
    save_faces(output, faces, shape, count=N_DISPLAY, seed=SEED)

    print("\nClean RMSE at time checkpoints:")
    ckpt_header = " ".join(f"{f'RMSE@{t:g}s':>12}" for t in REPORT_TIMES)
    print(f"{'Method':13} {ckpt_header} {'Steps':>9} {'Time (s)':>10}")
    for row in rows:
        method, steps = row[0], row[1]
        ckpts = row[2:2 + len(REPORT_TIMES)]
        secs = row[-1]
        ckpt_cols = " ".join(f"{val:12.6f}" for val in ckpts)
        print(f"{method:13} {ckpt_cols} {steps:9d} {secs:10.2f}")

    print("\nFinal comparison:")
    print(f"{'Method':13} {'Objective':>14} {'L1 fidelity':>13} "
          f"{'Observed RE':>13} {'Final RMSE':>12} {'Time (s)':>11}")
    for row in rows:
        method = row[0]
        f, l1, ore, crmse, secs = row[-5:]
        print(f"{method:13} {f:14.3f} {l1:13.3f} "
              f"{ore:13.6f} {crmse:12.6f} {secs:11.2f}")

    print("Figures: objective.pdf, relative_recovery_error.pdf, faces_all.pdf, "
          "one faces_*.pdf per row")
    print("Saved in:", output)


if __name__ == "__main__":
    main()