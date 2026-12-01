"""Simple publication-style figures shared by main.py and compare_gillis.py."""

import re
import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    "Pol": ("-", "o"),
    "Log": ("-", "s"),
    "Log-Lin": ("-", "^"),
    "Geo": ("-", "D"),
    "CD": ("-", "x"),
}


def prepare_curve(iterations, values, first_iteration=0, best_so_far=False):
    """Transform plotted data only; leave the solver history unchanged.

    `first_iteration` is the first stored iteration (or CD sweep) to display.
    The running minimum is computed from iteration 0 BEFORE cropping.
    """
    if not isinstance(first_iteration, int) or isinstance(first_iteration, bool) or first_iteration < 0:
        raise ValueError("first_iteration must be a nonnegative integer")

    x = np.asarray(iterations, dtype=float)
    y = np.asarray(values, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) == 0:
        raise ValueError("Each curve needs two nonempty 1D arrays of equal length")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Curve coordinates must be finite")
    if first_iteration >= len(x):
        raise ValueError(
            f"First displayed iteration {first_iteration} is outside the "
            f"available history (0 through {len(x) - 1})"
        )

    if best_so_far:
        y = np.minimum.accumulate(y)
    return x[first_iteration:], y[first_iteration:]


def save_curve(output, filename, curves, ylabel, xlabel="Iteration",
               first_iteration=0, best_so_far=False, log_y=True,
               xlim=None, xticks=None):
    """Save one PDF figure, with independently selectable plot controls.

    curves: {name: (x_array, values)}. Histories have one entry per iteration.
    For CD, each entry corresponds to one complete sweep. The x coordinates
    can be iteration indices or measured optimization time.
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.7))
    for name, (iterations, values) in curves.items():
        x, y = prepare_curve(iterations, values,
                             first_iteration=first_iteration,
                             best_so_far=best_so_far)
        if xlim is not None and xlim[1] is not None:
            # Keep points through the first crossing of xmax so the curve reaches
            # the right border without letting later points skew markevery/y-limits.
            end = int(np.searchsorted(x, xlim[1], side="right")) + 1
            x = x[:min(len(x), end)]
            y = y[:min(len(y), end)]
        if log_y and np.any(y <= 0):
            plt.close(fig)
            raise ValueError(f"Cannot use a logarithmic y-axis for {name}: "
                             "plotted values must be positive")
        linestyle, marker = STYLES.get(name, ("-", "+"))
        zorder = 2 if name == "CD" else 3
        ax.plot(x, y, linestyle=linestyle, marker=marker,
                markevery=max(1, len(x) // 12), markersize=6.5,
                linewidth=3, label=name, zorder=zorder)
    if log_y:
        ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(xlim)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    # ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", fontsize=15, frameon=True,
              fancybox=False, framealpha=0.95, facecolor="white",
              edgecolor="#aaaaaa", handlelength=2)
    fig.tight_layout()
    fig.savefig(output / filename)
    plt.close(fig)


def save_faces(output, images, image_shape, count=6, seed=42):
    """Save one combined face illustration AND one separate PDF per row.

    images: ordered mapping {'Clean': matrix, 'Corrupted': matrix, ...}
    All rows show identical sampled columns with fixed grayscale scaling.
    """
    count = min(count, next(iter(images.values())).shape[1])
    selected = np.random.default_rng(seed).choice(
        next(iter(images.values())).shape[1], size=count, replace=False
    )
    # Entire comparison is kept, as requested.
    fig, axes = plt.subplots(len(images), count,
                             figsize=(1.60 * count, 1.50 * len(images)), squeeze=False)
    for i, (label, matrix) in enumerate(images.items()):
        for j, index in enumerate(selected):
            axes[i, j].imshow(np.clip(matrix[:, index].reshape(image_shape), 0, 1),
                              cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[i, j].axis("off")
    # Re-apply text labels after axes are hidden.
    for i, label in enumerate(images):
        axes[i, 0].text(-0.12, 0.5, label, ha="right", va="center",
                        transform=axes[i, 0].transAxes, fontsize=10)
    fig.subplots_adjust(left=0.14, right=0.995, bottom=0.015,
                        top=0.995, wspace=0.09, hspace=0.11)
    fig.savefig(output / "faces_all.pdf")
    plt.close(fig)

    for label, matrix in images.items():
        safe_name = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        fig, axes = plt.subplots(1, count, figsize=(1.65 * count, 1.95), squeeze=False)
        for j, index in enumerate(selected):
            axes[0, j].imshow(np.clip(matrix[:, index].reshape(image_shape), 0, 1),
                              cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[0, j].axis("off")
        fig.subplots_adjust(left=0.015, right=0.985, bottom=0.04,
                            top=0.96, wspace=0.10)
        fig.savefig(output / f"faces_{safe_name}.pdf")
        plt.close(fig)