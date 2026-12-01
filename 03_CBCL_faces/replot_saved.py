"""Regenerate the two convergence PDFs from saved CSV histories.

This does NOT rerun PSGA or coordinate descent. Run: py replot_saved.py
"""

from pathlib import Path
import csv
import ast
import numpy as np
from face_data import load_cbcl_faces

from figures_cbcl import save_curve


# ----------------------- Change settings here -----------------------
RESULTS_FOLDER = Path(__file__).resolve().parent / "results"
EXPERIMENT_FOLDER = None  # None: most recent experiment; or Path(r"results/your_experiment")

PLOT_LOG_Y = True
PLOT_BEST_SO_FAR = True
PLOT_FROM_ITERATION = 5
PLOT_X_AXIS = "iteration"  # "iteration" or "time"; choose "time" for CD comparison
# --------------------------------------------------------------------


def main():
    if EXPERIMENT_FOLDER is None:
        folders = [p for p in RESULTS_FOLDER.iterdir()
                   if p.is_dir() and list(p.glob("history_*.csv"))]
        if not folders:
            raise FileNotFoundError("No experiment with saved CSV histories found")
        folder = max(folders, key=lambda p: p.stat().st_mtime_ns)
    else:
        folder = Path(EXPERIMENT_FOLDER)

    if PLOT_X_AXIS not in ("iteration", "time"):
        raise ValueError("PLOT_X_AXIS must be 'iteration' or 'time'")

    # Reload the same clean subset to normalize the already-saved clean RMSE.
    params = {}
    param_file = folder / "parameters.txt"
    if param_file.exists():
        for line in param_file.read_text(encoding="utf-8").splitlines():
            if " = " in line:
                key, val = line.split(" = ", 1)
                if key in ("N_FACES", "SEED", "CORRUPTION"):
                    params[key] = ast.literal_eval(val)
    _, clean, _ = load_cbcl_faces(
        Path(__file__).resolve().parent / "data" / "face",
        n_faces=params.get("N_FACES", 500),
        corruption=params.get("CORRUPTION", 0.10),
        seed=params.get("SEED", 42),
    )
    clean_rms = float(np.sqrt(np.mean(clean ** 2)))

    obj_curves, error_curves = {}, {}
    for method in ("Pol", "Log", "Log-Lin", "Geo", "CD"):
        file = folder / f"history_{method}.csv"
        if not file.exists():
            continue
        with file.open(newline="", encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        if not data:
            continue
        if PLOT_X_AXIS == "time":
            x = [float(row["optimization_seconds"]) for row in data]
        else:
            index_col = "sweep" if method == "CD" else "iteration"
            x = [int(row[index_col]) for row in data]
        objective_key = "balanced_lift_objective" if method == "CD" else "objective"
        obj_curves[method] = (x, [float(row[objective_key]) for row in data])
        error_curves[method] = (x, [float(row["clean_rmse"]) / clean_rms for row in data])

    if not obj_curves:
        raise ValueError(f"No usable history CSV files in {folder}")

    xlabel = ("Optimization time (s)" if PLOT_X_AXIS == "time" else
              "Iteration / CD sweep" if "CD" in obj_curves else "Iteration $k$")
    suffix = "best" if PLOT_BEST_SO_FAR else "actual"
    suffix += f"_from{PLOT_FROM_ITERATION}"

    obj_label = ("Best objective so far" if PLOT_BEST_SO_FAR else
                 r"Objective $f(W^k)$ (CD: balanced lift)" if "CD" in obj_curves else
                 r"RDMF objective $f(W^k)$")
    residual_label = ("Best relative recovery error so far" if PLOT_BEST_SO_FAR else
                      r"$\|X^k-X_{\mathrm{clean}}\|_F/\|X_{\mathrm{clean}}\|_F$")

    save_curve(folder, f"objective_{suffix}.pdf", obj_curves, obj_label,
               xlabel=xlabel, first_iteration=PLOT_FROM_ITERATION,
               best_so_far=PLOT_BEST_SO_FAR, log_y=PLOT_LOG_Y)
    save_curve(folder, f"relative_recovery_error_{suffix}.pdf", error_curves,
               residual_label, xlabel=xlabel, first_iteration=PLOT_FROM_ITERATION,
               best_so_far=PLOT_BEST_SO_FAR, log_y=PLOT_LOG_Y)
    print(f"Saved two new PDFs in {folder}")
    print(f"Suffix: {suffix}; logarithmic y-axis: {PLOT_LOG_Y}")


if __name__ == "__main__":
    main()
