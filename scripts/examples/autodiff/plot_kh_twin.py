"""Publication 4-panel figure for the 2D Kelvin-Helmholtz twin experiment (kh_twin.py).

    python -m scripts.examples.autodiff.plot_kh_twin \
        npz=/ptmp/uli/luna-paper-out/kh_twin_luna.npz \
        out=code_paper_figs/autodiff_kh_twin.pdf

Panels:
  (a) True evolved density rho_true(x, y) at T = 20 t_g.
  (b) Reconstructed evolved density rho_rec(x, y) from best cold start (shared colorbar).
  (c) True vs recovered 10 Fourier seed controls (a_k, b_k for k = 2..6).
  (d) L-BFGS-B velocity loss L and relative IC error ||v_y(p) - v_y(p*)|| / ||v_y(p*)|| across 4 starts.
"""

import sys

import numpy as np

from scripts.validation.plots._plotkit import mpl, save


def main(npz="kh_twin_luna.npz", out="code_paper_figs/autodiff_kh_twin.pdf"):
    plt = mpl(style=True)
    from luna.utils.figstyle import decorate, legend

    d = np.load(npz, allow_pickle=True)
    rho_true = d["rho_true"]
    rho_rec = d["rho_rec"]
    p_true = d["p_true"]
    finals = d["finals"]
    H = d["histories"]
    g_adj = d["g_adjoint"]
    g_fwd = d["g_tangent"]
    g_fd = d["g_fd"]
    sc = float(np.linalg.norm(g_adj))
    rel_rf = float(np.linalg.norm(g_adj - g_fwd) / sc)
    rel_fd = float(np.linalg.norm(g_adj - g_fd) / sc)
    rho_rms = float(np.sqrt(np.mean((rho_rec - rho_true) ** 2)))
    rho_max = float(np.max(np.abs(rho_rec - rho_true)))

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))
    fig.subplots_adjust(wspace=0.28, hspace=0.30)

    vmin = float(min(rho_true.min(), rho_rec.min()))
    vmax = float(max(rho_true.max(), rho_rec.max()))

    # --- (a) True evolved density ---
    ax = axes[0, 0]
    im0 = ax.imshow(
        rho_true.T,
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.text(
        0.04,
        0.94,
        r"(a) Truth $\rho_{\rm true}(T=20\,t_g)$",
        transform=ax.transAxes,
        fontsize=11,
        color="white",
        fontweight="bold",
        va="top",
        ha="left",
    )
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label(r"$\rho$", fontsize=12)

    # --- (b) Reconstructed evolved density ---
    ax = axes[0, 1]
    im1 = ax.imshow(
        rho_rec.T,
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.text(
        0.03,
        0.94,
        rf"(b) Recovered (RMS {rho_rms:.1e})",
        transform=ax.transAxes,
        fontsize=10.5,
        color="white",
        fontweight="bold",
        va="top",
        ha="left",
    )
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label(r"$\rho$", fontsize=12)

    # --- (c) 10 Fourier seed controls ---
    ax = axes[1, 0]
    idx = np.arange(10)
    labels = [f"${s}_{k}$" for k in range(2, 7) for s in ("a", "b")]
    ax.bar(
        idx,
        p_true * 1e3,
        width=0.58,
        color="#1f77b4",
        alpha=0.45,
        edgecolor="#1f77b4",
        lw=1.2,
        label=r"Truth $p^*$",
    )
    for s in range(finals.shape[0]):
        ax.plot(
            idx,
            finals[s] * 1e3,
            "o",
            ms=5.5,
            color="#d95f02",
            alpha=0.85,
            label="Recovered (4 starts)" if s == 0 else None,
        )
    ax.axhline(0.0, color="0.4", lw=0.9)
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_xlabel("Fourier seed mode")
    ax.set_ylabel(r"Amplitude ($\times 10^{-3}\,\Delta V$)")
    ax.text(
        0.04,
        0.06,
        rf"(c)  $\|g-g_{{\rm fwd}}\|/\|g\|={rel_rf:.1e}$, $\|g-g_{{\rm FD}}\|/\|g\|={rel_fd:.1e}$",
        transform=ax.transAxes,
        fontsize=10,
        va="bottom",
        ha="left",
    )
    decorate(ax)
    ax.xaxis.grid(False)
    legend(ax, loc="upper right", fontsize=10.5)

    # --- (d) L-BFGS-B loss & IC error vs iteration ---
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ic_finals = []
    for s in range(H.shape[0]):
        L = H[s, :, 0]
        ic = H[s, :, 1]
        valid = np.isfinite(L) & (L > 0)
        it = np.arange(1, valid.sum() + 1)
        ax.semilogy(
            it,
            L[valid],
            "-",
            color="#1b9e77",
            lw=1.6,
            alpha=0.85,
            label=r"Velocity loss $L$" if s == 0 else None,
        )
        ax2.semilogy(
            it,
            ic[valid],
            "--",
            color="#7570b3",
            lw=1.5,
            alpha=0.85,
            label=r"IC error $\|p-p^*\|/\|p^*\|$" if s == 0 else None,
        )
        ic_finals.append(float(ic[valid][-1]))
    ax.set_xlabel("L-BFGS-B gradient evaluations")
    ax.set_ylabel(r"Velocity loss $L(p)$", color="#1b9e77")
    ax2.set_ylabel(r"Relative IC error $\|v_y - v_y^*\| / \|v_y^*\|$", color="#7570b3")
    ax.tick_params(axis="y", colors="#1b9e77")
    ax2.tick_params(axis="y", colors="#7570b3")
    decorate(ax)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.grid(False)
    # Combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=10.5)
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.text(
        0.04,
        0.06,
        f"(d)  4 starts: final IC err {min(ic_finals):.1e}\u2013{max(ic_finals):.1e}",
        transform=ax.transAxes,
        fontsize=10.5,
        va="bottom",
        ha="left",
    )

    save(fig, out, also_png=True, close=True)
    print(
        f"wrote {out} (+ .png) | rel_rf={rel_rf:.2e} | rel_fd={rel_fd:.2e} | "
        f"ic_err={min(ic_finals):.2e}..{max(ic_finals):.2e} | rho_max={rho_max:.2e}"
    )


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
