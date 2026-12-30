"""Gresho vortex radial v_phi diagnostic.

v_phi(r) at t = 3.0 for the Gresho HLLC resolution scan (Nx ∈ {256, 512, 1024, 2048});
the black line is the steady analytic profile, which is also the initial condition.
The analytic Gresho profile is piecewise-linear with a peak at r=0.2 and
v_phi=0 outside r=0.4; HLLC dissipates this peak due to its low-Mach
over-dissipation. Resolution sweep shows convergence behaviour.

    python -m scripts.validation.plots.gresho_grid [root=snapshots] [nx=256,512,1024,2048]

Output: code_paper_figs/gresho_vphi_vs_radius.{pdf,png}
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from luna.file_io.read_snapshot import read_snapshot
from luna.utils.figstyle import apply_style, decorate, FIGSIZE
from scripts.validation.plots._plotkit import save

apply_style()


RESOLUTIONS = [256, 512, 1024, 2048]
# t_end=3.0, time_bet_snaps=0.3 -> snapdir_NN at t = 0.3*NN
SNAP_LATE = 10  # t = 3.0


def _load_vphi(Nx, snap_idx, root="snapshots"):
    d = os.path.join(root, f"gresho_hllc_Nx{Nx}_M0.01", f"snapdir_{snap_idx:03d}")
    if not os.path.isdir(d):
        return None
    snap = read_snapshot(d)
    vx = snap["vx"]
    vy = snap["vy"]
    Lx = snap["Lx"]
    Ly = snap["Ly"]
    dx = Lx / Nx
    dy = Ly / Nx
    x = (np.arange(Nx) + 0.5) * dx - 0.5 * Lx
    y = (np.arange(Nx) + 0.5) * dy - 0.5 * Ly
    X, Y = np.meshgrid(x, y, indexing="ij")
    R = np.sqrt(X * X + Y * Y)
    R_safe = np.where(R > 0, R, 1.0)
    # v_phi = phi-hat . v = (-Y vx + X vy) / R
    v_phi = (-Y * vx + X * vy) / R_safe

    n_bins = 50
    edges = np.linspace(0, 0.5, n_bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    R_flat = R.ravel()
    vphi_flat = v_phi.ravel()
    counts, _ = np.histogram(R_flat, bins=edges)
    counts = np.maximum(counts, 1)
    sums, _ = np.histogram(R_flat, bins=edges, weights=vphi_flat)
    sums2, _ = np.histogram(R_flat, bins=edges, weights=vphi_flat * vphi_flat)
    mean = sums / counts
    var = sums2 / counts - mean**2
    std = np.sqrt(np.maximum(var, 0.0))
    return {"r": centers, "vphi_mean": mean, "vphi_std": std, "t": snap["t"]}


def _vphi_analytic(r):
    return np.where(r < 0.2, 5.0 * r, np.where(r < 0.4, 2.0 - 5.0 * r, 0.0))


def _plot_panel(ax, snap_idx, resolutions, root):
    cmap = plt.cm.viridis(np.linspace(0.0, 0.85, len(resolutions)))
    r_fine = np.linspace(0, 0.5, 400)
    ax.plot(r_fine, _vphi_analytic(r_fine), color="k", ls="-", lw=1.2, label="analytic", zorder=5)
    t = None
    for i, Nx in enumerate(resolutions):
        d = _load_vphi(Nx, snap_idx, root)
        if d is None:
            print(f"  no data: Nx={Nx} snap={snap_idx}")
            continue
        t = d["t"]
        ax.plot(d["r"], d["vphi_mean"], color=cmap[i], lw=2, label=rf"$N_x={Nx}$")
        ax.fill_between(
            d["r"],
            d["vphi_mean"] - d["vphi_std"],
            d["vphi_mean"] + d["vphi_std"],
            color=cmap[i],
            alpha=0.15,
            lw=0,
        )
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("$r$")
    ax.set_ylabel(r"$v_\phi$")
    if t is not None:  # time as in-axes text, not a title
        ax.text(0.04, 0.95, rf"$t = {t:.1f}$", transform=ax.transAxes, va="top", ha="left")
    ax.legend(loc="upper right")
    decorate(ax)


def main(outpath_stem="code_paper_figs/gresho_vphi_vs_radius", root="snapshots", resolutions=None):
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
    _plot_panel(ax, SNAP_LATE, list(resolutions or RESOLUTIONS), root)

    for ext in ("pdf", "png"):
        path = f"{outpath_stem}.{ext}"
        save(fig, path, dpi=180, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:])
    main(
        outpath_stem=kw.get("out", "code_paper_figs/gresho_vphi_vs_radius"),
        root=kw.get("root", "snapshots"),
        resolutions=[int(n) for n in kw["nx"].split(",")] if "nx" in kw else None,
    )
