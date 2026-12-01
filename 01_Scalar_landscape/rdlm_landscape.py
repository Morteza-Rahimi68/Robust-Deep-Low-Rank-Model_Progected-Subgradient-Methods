"""Separate 2D and 3D visualizations of an exact scalar RDLM objective:

    f(u, v) = |u*v - 1| + lam * |u**2 - v**2|,    lam = 0.5.

Global minimizers: (1, 1) and (-1, -1). Saddle point: (0, 0).
Weak convexity modulus: rho = 1 + 2*lam = 2.
Global sharpness constant: mu = 1/sqrt(2), certifying a stationary-free tube
of radius r < 2*mu/rho = 1/sqrt(2) around each global minimizer.

Run:
    python rdlm_landscape.py
Requirements:
    numpy, matplotlib
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import LinearSegmentedColormap

# ---------------------- Settings ----------------------
LAM = 0.5
DOMAIN = 2.0
TUBE_RADIUS = 0.5
GRID_2D = 1000
GRID_3D = 240
FIG_SIZE = (5.6, 5.6)
Z_FLOOR = -1.4
SAVE_DIR = Path(__file__).resolve().parent

# Truncated Inferno colormap (opt2_inferno_smooth)
INFERNO_CMAP = LinearSegmentedColormap.from_list(
    "inferno_trunc",
    plt.get_cmap("inferno")(np.linspace(0.08, 0.95, 256)),
)

# Accent colors (tube color distinct from cyan-blue minimizers)
LOW_ISO_COLOR = "#f5f5f5"
HIGH_ISO_COLOR = "#2b1010"
SURF_ISO_COLOR = "#ffffff"
MIN_COLOR = "#00b4d8"       # Cyan-blue for global minimizers
MIN_EDGE = "white"
SADDLE_COLOR = "white"      # White X with black outline for saddle point
SADDLE_EDGE = "black"
TUBE_COLOR = "#4ade80"      # Crisp emerald green for stationarity-free tube
# ------------------------------------------------------


def objective(u, v, lam=LAM):
    """Evaluates f(u, v) = |u*v - 1| + lam * |u**2 - v**2|."""
    return np.abs(u * v - 1.0) + lam * np.abs(u**2 - v**2)


def save_pdf(fig, stem):
    """Saves a standalone PDF with fixed physical page dimensions."""
    out_path = SAVE_DIR / f"{stem}.pdf"
    fig.savefig(out_path, format="pdf", facecolor="white")
    print(f"Saved {out_path.name}")


def contour_2d(lam=LAM, stem="RDLM_2D_contours_lam05"):
    """Generates and saves a standalone 2D contour plot."""
    coords = np.linspace(-DOMAIN, DOMAIN, GRID_2D)
    U, V = np.meshgrid(coords, coords)
    Z = objective(U, V, lam=lam)

    fig = plt.figure(figsize=FIG_SIZE, facecolor="white")
    ax = fig.add_axes([0.14, 0.13, 0.81, 0.81])

    ax.contourf(
        U, V, Z,
        levels=np.linspace(0.0, 5.0, 31),
        cmap=INFERNO_CMAP, vmin=0.0, vmax=5.0, extend="max",
    )

    low_iso = ax.contour(
        U, V, Z,
        levels=[0.25, 0.5, 1.0, 1.5, 2.0],
        colors=LOW_ISO_COLOR, linewidths=0.65, alpha=0.70,
    )
    high_iso = ax.contour(
        U, V, Z,
        levels=[3.0, 4.0],
        colors=HIGH_ISO_COLOR, linewidths=0.65, alpha=0.70,
    )
    ax.clabel(low_iso, inline=True, fontsize=7.5, fmt="%g")
    ax.clabel(high_iso, inline=True, fontsize=7.5, fmt="%g")

    if np.isclose(lam, 0.5):
        ax.scatter(
            [1, -1], [1, -1],
            s=85, marker="o",
            color=MIN_COLOR, edgecolors=MIN_EDGE, linewidths=0.85,
            label="Global minimizers", zorder=6,
        )
        ax.scatter(
            [0], [0],
            s=95, marker="X",
            color=SADDLE_COLOR, edgecolors=SADDLE_EDGE, linewidths=0.9,
            label="Saddle point", zorder=7,
        )
        for j, (u0, v0) in enumerate([(1, 1), (-1, -1)]):
            tube = Circle(
                (u0, v0), TUBE_RADIUS,
                fill=False, edgecolor=TUBE_COLOR,
                linestyle="-", linewidth=2.4,
                label="Stationarity-free tube" if j == 0 else None,
                zorder=5,
            )
            ax.add_patch(tube)
    else:
        u_pos = np.linspace(1.0 / DOMAIN, DOMAIN, 400)
        u_neg = np.linspace(-DOMAIN, -1.0 / DOMAIN, 400)
        ax.plot(
            u_pos, 1.0 / u_pos,
            color=TUBE_COLOR, linestyle="-", linewidth=2.3,
            label=r"Minimizer set ($uv = 1$)", zorder=5,
        )
        ax.plot(
            u_neg, 1.0 / u_neg,
            color=TUBE_COLOR, linestyle="-", linewidth=2.3,
            zorder=5,
        )
        ax.scatter(
            [1, -1], [1, -1],
            s=85, marker="o",
            color=MIN_COLOR, edgecolors=MIN_EDGE, linewidths=0.85,
            label="Balanced minimizers", zorder=6,
        )
        ax.scatter(
            [0], [0],
            s=95, marker="X",
            color=SADDLE_COLOR, edgecolors=SADDLE_EDGE, linewidths=0.9,
            label="Saddle point", zorder=7,
        )

    ax.set(
        xlabel=r"$u = W_2$",
        ylabel=r"$v = W_1$",
        xlim=(-DOMAIN, DOMAIN),
        ylim=(-DOMAIN, DOMAIN),
    )
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", framealpha=0.92, edgecolor="#cccccc", fontsize=9.5)

    save_pdf(fig, stem)
    return fig


def surface_3d(lam=LAM, stem="RDLM_3D_surface_lam05"):
    """Generates and saves a standalone shaded 3D surface plot with floor contours."""
    coords = np.linspace(-DOMAIN, DOMAIN, GRID_3D)
    U, V = np.meshgrid(coords, coords)
    Z = objective(U, V, lam=lam)

    fig = plt.figure(figsize=FIG_SIZE, facecolor="white")
    ax = fig.add_axes([0.02, 0.03, 0.88, 0.92], projection="3d")
    ax.set_facecolor("white")

    # Floor contour projection at z = Z_FLOOR
    ax.contourf(
        U, V, Z,
        zdir="z", offset=Z_FLOOR,
        levels=np.linspace(0.0, 5.0, 21),
        cmap=INFERNO_CMAP, vmin=0.0, vmax=5.0, alpha=0.28,
    )
    ax.contour(
        U, V, Z,
        zdir="z", offset=Z_FLOOR,
        levels=[0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0],
        cmap=INFERNO_CMAP, vmin=0.0, vmax=5.0, linewidths=0.9,
    )

    # Smooth shaded 3D surface + subtle level curves
    ax.plot_surface(
        U, V, Z,
        cmap=INFERNO_CMAP, vmin=0.0, vmax=5.0,
        rcount=160, ccount=160,
        linewidth=0, antialiased=True, shade=True,
    )
    ax.contour(
        U, V, Z,
        levels=[0.25, 0.75, 1.5, 2.5, 3.5, 4.5],
        colors=SURF_ISO_COLOR, linewidths=0.55, alpha=0.45,
    )

    if np.isclose(lam, 0.5):
        # Minimizers on the surface and projected onto the floor
        ax.scatter(
            [1, -1], [1, -1], [0.07, 0.07],
            marker="o", s=75,
            color=MIN_COLOR, edgecolors=MIN_EDGE, linewidths=0.85,
            depthshade=False, zorder=10,
        )
        ax.scatter(
            [1, -1], [1, -1], [Z_FLOOR, Z_FLOOR],
            marker="o", s=38,
            color=MIN_COLOR, edgecolors=MIN_EDGE, linewidths=0.6,
            depthshade=False, zorder=5,
        )
    else:
        u_pos = np.linspace(1.0 / DOMAIN, DOMAIN, 300)
        u_neg = np.linspace(-DOMAIN, -1.0 / DOMAIN, 300)
        for u_branch in (u_pos, u_neg):
            ax.plot(
                u_branch, 1.0 / u_branch, np.full_like(u_branch, 0.04),
                color=TUBE_COLOR, linestyle="--", linewidth=2.0, zorder=9,
            )
            ax.plot(
                u_branch, 1.0 / u_branch, np.full_like(u_branch, Z_FLOOR),
                color=TUBE_COLOR, linestyle="--", linewidth=1.3, zorder=5,
            )
        ax.scatter(
            [1, -1], [1, -1], [0.07, 0.07],
            marker="o", s=75,
            color=MIN_COLOR, edgecolors=MIN_EDGE, linewidths=0.85,
            depthshade=False, zorder=10,
        )

    # Saddle point on the surface
    ax.scatter(
        [0], [0], [1.07],
        marker="X", s=95,
        color=SADDLE_COLOR, edgecolors=SADDLE_EDGE, linewidths=0.9,
        depthshade=False, zorder=11,
    )

    # Orientation aligned with 2D contour: (-1, -1) bottom-left, (+1, +1) top-right
    ax.view_init(elev=36, azim=-110)
    ax.set_box_aspect((1.0, 1.0, 0.72), zoom=0.88)
    ax.set(
        xlabel=r"$u = W_2$",
        ylabel=r"$v = W_1$",
        zlabel=r"$f(u,v)$",
        xlim=(-DOMAIN, DOMAIN),
        ylim=(-DOMAIN, DOMAIN),
        zlim=(Z_FLOOR, 5.1),
    )
    ax.xaxis.labelpad = 6
    ax.yaxis.labelpad = 6
    ax.zaxis.labelpad = 6
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_zticks([0, 1, 2, 3, 4, 5])

    # Pure white background panes with thin light-gray outer frame, no gridlines
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#d6d6d6")

    save_pdf(fig, stem)
    return fig


if __name__ == "__main__":
    # Verify exact theoretical constants for lam = 0.5
    rho = 1.0 + 2.0 * LAM
    mu = 1.0 / np.sqrt(2.0)
    exclusion_bound = 2.0 * mu / rho
    assert TUBE_RADIUS < exclusion_bound
    print(
        f"lam={LAM:g}: rho={rho:g}, mu={mu:.6g}, "
        f"certified tube radius {TUBE_RADIUS:g} < {exclusion_bound:.6g}"
    )

    fig_2d = contour_2d(lam=LAM, stem="RDLM_2D_contours_lam05")
    fig_3d = surface_3d(lam=LAM, stem="RDLM_3D_surface_lam05")

    # Uncomment below to also generate and display lam = 0.0
    # fig_2d_unreg = contour_2d(lam=0.0, stem="RDLM_2D_contours_lam00")
    # fig_3d_unreg = surface_3d(lam=0.0, stem="RDLM_3D_surface_lam00")

    plt.show()