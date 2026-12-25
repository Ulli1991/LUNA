"""Publication 4-panel figure for 3D field-level inference (field_inference.py).

    python -m scripts.examples.autodiff.plot_field_inference \
        npz=/ptmp/uli/luna-paper-out/field_inference_64.npz \
        npz32=/ptmp/uli/luna-paper-out/field_inference_32.npz \
        out=code_paper_figs/autodiff_field_inference.pdf

Panels (1x4 horizontal MNRAS full-width strip):
  (a) Mid-plane slice of optimized velocity perturbation |v_best - v_0| (3D control field).
  (b) Target column density map ("LUNA").
  (c) Emergent 3D hydro column density int rho dz at t_end = L / (2 v_rms) (shared color scale).
  (d) Adam MSE convergence vs iteration (both 32^3 [98k controls] and 64^3 [786k controls] when given).
"""

import os
import sys

import numpy as np

from scripts.validation.plots._plotkit import mpl, save


def main(
    npz="field_inference_64.npz", npz32="", out="code_paper_figs/autodiff_field_inference.pdf"
):
    plt = mpl(style=True)
    import matplotlib.gridspec as gridspec
    from luna.utils.figstyle import decorate, legend

    if not os.path.isfile(npz) and npz32 and os.path.isfile(npz32):
        npz, npz32 = npz32, ""

    d = np.load(npz, allow_pickle=True)
    d32 = np.load(npz32, allow_pickle=True) if (npz32 and os.path.isfile(npz32)) else None

    n = int(d["n"])
    v0 = d["v0"]
    vb = d["v_best"]
    dv_mag = np.sqrt(np.sum((vb - v0) ** 2, axis=0))
    dv_slice = dv_mag[:, :, n // 2]
    target = d["target"]
    col = d["column"]
    losses = d["losses"]
    checks = d["checks"]
    fd_err = float(np.max(np.abs(checks[:, 0] - checks[:, 1]) / np.abs(checks[:, 1])))

    fig = plt.figure(figsize=(19.4, 4.2))
    gs = gridspec.GridSpec(
        1,
        8,
        width_ratios=[1.0, 0.048, 0.56, 1.0, 1.0, 0.048, 0.72, 1.15],
        wspace=0.14,
    )

    # --- (a) Mid-plane optimized velocity perturbation |v_best - v0| ---
    ax0 = fig.add_subplot(gs[0, 0])
    cax0 = fig.add_subplot(gs[0, 1])
    fig.add_subplot(gs[0, 2]).axis("off")
    im0 = ax0.imshow(
        dv_slice.T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", aspect="equal"
    )
    ax0.set_xlabel(r"$x$")
    ax0.set_ylabel(r"$y$")
    ax0.text(
        0.04,
        0.94,
        rf"(a) $|\Delta\mathbf{{v}}_0|$ ($z=0.5$, ${n}^3$)",
        transform=ax0.transAxes,
        fontsize=10.5,
        color="white",
        fontweight="bold",
        va="top",
        ha="left",
    )
    cb0 = fig.colorbar(im0, cax=cax0)
    cb0.set_label(r"$|\mathbf{v}_{\rm opt}-\mathbf{v}_0|/c_s$", fontsize=11)

    vmin = float(min(target.min(), col.min()))
    vmax = float(max(target.max(), col.max()))

    # --- (b) Target column density ---
    ax1 = fig.add_subplot(gs[0, 3])
    ax1.imshow(
        target.T,
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$y$")
    ax1.text(
        0.04,
        0.94,
        r"(b) Target $\Sigma_{\rm tgt}$",
        transform=ax1.transAxes,
        fontsize=10.5,
        color="white",
        fontweight="bold",
        va="top",
        ha="left",
    )

    # --- (c) Achieved evolved column density (shared colorbar with target) ---
    ax2 = fig.add_subplot(gs[0, 4])
    cax2 = fig.add_subplot(gs[0, 5])
    fig.add_subplot(gs[0, 6]).axis("off")
    im2 = ax2.imshow(
        col.T,
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    ax2.set_xlabel(r"$x$")
    ax2.set_yticklabels([])
    ax2.text(
        0.04,
        0.94,
        r"(c) Evolved $\Sigma(t_{\rm end})$",
        transform=ax2.transAxes,
        fontsize=10.5,
        color="white",
        fontweight="bold",
        va="top",
        ha="left",
    )
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label(r"$\Sigma / \bar{\Sigma}$", fontsize=11)

    # --- (d) Adam MSE convergence ---
    ax3 = fig.add_subplot(gs[0, 7])
    it = np.arange(1, len(losses) + 1)
    if d32 is not None:
        n32 = int(d32["n"])
        l32 = d32["losses"]
        ax3.semilogy(
            np.arange(1, len(l32) + 1),
            l32,
            "--",
            color="#1f77b4",
            lw=1.8,
            label=rf"${n32}^3$ ({3 * n32**3:,} ctrl)",
        )
    ax3.semilogy(it, losses, "-", color="#d95f02", lw=2.0, label=rf"${n}^3$ ({3 * n**3:,} ctrl)")
    ax3.set_xlabel("Adam iteration")
    ax3.set_ylabel("Column-density MSE")
    ax3.text(
        0.04,
        0.06,
        f"(d)  FD rel. err $\\leq {fd_err:.1e}$\n"
        rf"MSE: ${losses[0]:.1e} \to {losses.min():.1e}$",
        transform=ax3.transAxes,
        fontsize=9.8,
        va="bottom",
        ha="left",
    )
    decorate(ax3)
    legend(ax3, loc="upper right", fontsize=10)

    save(fig, out, also_png=True, close=True)
    print(
        f"wrote {out} (+ .png) | n={n} ({3 * n**3} controls) | MSE {losses[0]:.2e}->{losses.min():.2e} | fd_err={fd_err:.2e}"
    )


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
