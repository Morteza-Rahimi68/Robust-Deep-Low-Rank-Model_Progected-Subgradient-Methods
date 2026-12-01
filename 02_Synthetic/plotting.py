"""Generate three separate best-so-far PDF figures for the RDMF experiment.

Drop-in replacement for the existing main.py call:
    figures = make_figures(results, out, plot_iter=plot_iter, plot_orbit=orbit)

The optimizer's original histories remain unchanged. Orbit distances are
numerical estimates, not certified distances to the minimizer manifold.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save PDFs without requiring a desktop display.
import matplotlib.pyplot as plt
import numpy as np


# Match the supplied CBCL figure (no coordinate-descent curve in this experiment).
STYLES = {
    "Pol":     {"linestyle": "-",  "color": "#1f77b4", "marker": "o"},
    "Log":     {"linestyle": "-", "color": "#ff7f0e", "marker": "s"},
    "Log-Lin": {"linestyle": "-", "color": "#2ca02c", "marker": "^"},
    "Geo1":     {"linestyle": "-",  "color": "#d62728", "marker": "v"},
    "Geo2":     {"linestyle": "-",  "color": "#9B17E2", "marker": "D"},
}


def best_so_far(values, *, allow_missing=False):
    """Running minimum; optionally ignore NaNs from unsampled orbit diagnostics.

    A missing value is not an observation, so it cannot lower the best-so-far
    value. Before the first valid observation, the returned value is NaN.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Metric histories must be one-dimensional.")
    if not allow_missing and not np.isfinite(arr).all():
        raise ValueError("Encountered a nonfinite recorded metric value.")
    if np.any(np.isfinite(arr) & (arr < 0)):
        raise ValueError("A distance, error, or nonnegative loss is negative.")
    if not allow_missing and arr.size == 0:
        raise ValueError("Cannot plot an empty history.")
    if allow_missing:
        arr = np.where(np.isfinite(arr), arr, np.inf)
    result = np.minimum.accumulate(arr)
    return np.where(np.isfinite(result), result, np.nan)


def _plot_metric(histories, outdir, filename, metric, ylabel,
                 plot_iter, allow_missing=False, running_min=True):
    """Plot the best-so-far history of one metric and return its PDF Path."""
    fig, ax = plt.subplots(figsize=(8.6, 5.5), facecolor="white")
    ax.set_facecolor("white")
    plotted = 0
    order = [m for m in STYLES if m in histories]
    order += [m for m in histories if m not in STYLES]

    for method in order:
        history = histories[method]
        if metric not in history:
            raise KeyError(f"History for {method!r} lacks {metric!r}.")
        raw = np.asarray(history[metric], dtype=float)
        iterations = np.asarray(history.get("iteration", np.arange(len(raw))))
        if iterations.ndim != 1 or len(iterations) != len(raw):
            raise ValueError(f"Invalid iteration history for {method!r}.")
        if np.any(np.diff(iterations) < 0):
            raise ValueError(f"Iterations are not sorted for {method!r}.")

        # Keep only k <= plot_iter, including iteration zero.
        mask = iterations <= plot_iter
        x = iterations[mask]
        y = (best_so_far(raw[mask], allow_missing=allow_missing)
             if running_min else raw[mask])
        # Zero cannot appear on a logarithmic axis; do not invent a floor.
        visible = np.isfinite(y) & (y > 0)
        if not np.any(visible):
            continue

        style = STYLES.get(method, {"color": "black", "linestyle": "-", "marker": "o"})
        ax.plot(
            x[visible], y[visible], label=method,
            linewidth=3.0, markersize=6.5,
            markevery=max(1, int(np.sum(visible)) // 12),
            **style,
        )
        plotted += 1

    plt.rcParams["axes.formatter.use_mathtext"] = True
    ax.set_xlim(0, plot_iter)
    ax.set_yscale("log")
    ax.set_xlabel(r"Iteration $k$", fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(axis="both", labelsize=16)
    # ax.grid(False, which="major", color="#d3d3d3", linewidth=0.75, alpha=0.65)
    # ax.grid(False, which="minor")

    if not plotted:
        plt.close(fig)
        raise ValueError(f"No positive observations to plot for metric {metric!r}.")
    ax.legend(loc="lower left", fontsize=15, frameon=True,
              fancybox=False, framealpha=0.95, facecolor="white",
              edgecolor="#aaaaaa", handlelength=2.3)
    fig.tight_layout()
    path = Path(outdir) / filename
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return path


def make_figures(results, out_dir, plot_iter=2000, plot_orbit=True,
                 best_so_far=True):
    """Create 2 or 3 separate best-so-far PDFs and return {name: Path}.

    This EXACT interface matches the call and return handling in main.py.
    The output directory is the timestamped folder created by main.py.
    """
    if int(plot_iter) != plot_iter or plot_iter < 1:
        raise ValueError("plot_iter must be a positive integer.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "objective": _plot_metric(
            results, out_dir,
            "fig_best_objective.pdf" if best_so_far else "fig_objective_raw.pdf",
            "loss",
            (r"Best objective value" if best_so_far
             else r"Objective $f(W^k)$"),
            plot_iter, running_min=best_so_far,
        )
    }
    if plot_orbit:
        files["orbit_distance"] = _plot_metric(
            results, out_dir, "fig_best_orbit_distance.pdf", "orbit_distance_est",
            r"Best estimated distance to $\mathcal{W}^*_+$", plot_iter,
            allow_missing=True,
        )
    files["relative_error"] = _plot_metric(
        results, out_dir, "fig_best_relative_error.pdf", "relative_product_error",
        "Best relative reconstruction error", plot_iter,
    )
    return files
