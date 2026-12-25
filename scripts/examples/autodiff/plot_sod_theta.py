"""Publication 4-panel figure for the 1D Sod shock-tube autodiff benchmark (sod_theta.py).

    python -m scripts.examples.autodiff.plot_sod_theta \
        npz=/ptmp/uli/luna-paper-out/sod_theta_luna.npz \
        cost=/ptmp/uli/luna-paper-out/sod_theta_luna_cost.npy \
        out=code_paper_figs/autodiff_sod_theta.pdf

Panels:
  (a) Finite-difference convergence certificate (central & closer one-sided vs jax.grad / jax.jacfwd).
  (b) Per-cell initial-state sensitivity map dJ/dU_0(x) (density, momentum, total energy).
  (c) 6-parameter inverse problem from final density alone (8 cold starts, L-BFGS-B).
  (d) Step-time scaling of forward, tangent (JVP), and reverse gradient (VJP) vs grid size N_x.
"""

import os
import sys

import numpy as np

from scripts.validation.plots._plotkit import mpl, save


def main(npz="sod_theta_luna.npz", cost="", out="code_paper_figs/autodiff_sod_theta.pdf"):
    plt = mpl(style=True)
    from luna.utils.figstyle import decorate, legend

    d = np.load(npz, allow_pickle=True)
    THETA_SOD = np.array([1.0, 1.0, 0.0, 0.125, 0.1, 0.0])

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    fig.subplots_adjust(wspace=0.28, hspace=0.30)

    # --- (a) FD convergence certificate ---
    ax = axes[0, 0]
    hs = d["hs"]
    fd_c = d["fd_central"]
    fd_o = d["fd_onesided"]
    g_rev = d["g_adjoint"]
    g_fwd = d["g_tangent"]
    rel_rf = float(np.max(np.abs(g_rev - g_fwd)) / np.max(np.abs(g_rev)))

    ax.loglog(hs, fd_c, "o-", color="#1f77b4", lw=2.0, ms=6, label="Central FD")
    ax.loglog(hs, fd_o, "s--", color="#d95f02", lw=2.0, ms=6, label="Closer one-sided FD")
    # Reference O(h) and O(h^2) guide segments anchored in the asymptotic region
    h_ref = np.array([1e-5, 1e-2])
    ax.loglog(
        h_ref,
        0.25 * fd_c[0] * (h_ref / hs[0]) ** 2,
        ":",
        color="0.45",
        lw=1.3,
        label=r"$\propto h^2$",
    )
    ax.loglog(
        h_ref, 0.35 * fd_o[0] * (h_ref / hs[0]), "-.", color="0.45", lw=1.3, label=r"$\propto h$"
    )
    ax.invert_xaxis()
    ax.set_xlabel(r"Step size $h$")
    ax.set_ylabel(r"$\|\mathbf{g}_{\rm AD} - \mathbf{g}_{\rm FD}\|_2 / \|\mathbf{g}_{\rm AD}\|_2$")
    ax.text(
        0.04,
        0.06,
        rf"(a)  $\|\mathbf{{g}}_{{\rm rev}} - \mathbf{{g}}_{{\rm fwd}}\|_\infty / \|\mathbf{{g}}\|_\infty = {rel_rf:.1e}$",
        transform=ax.transAxes,
        fontsize=11,
        va="bottom",
        ha="left",
    )
    decorate(ax)
    legend(ax, loc="upper right", fontsize=11)

    # --- (b) Per-cell sensitivity map dJ/dU0 (interior domain of dependence; boundary ghost-adjacent cells clipped) ---
    ax = axes[0, 1]
    x = d["x"]
    sens = d["dJdU0_noisy"] if "dJdU0_noisy" in d else d["dJdU0"]
    interior = (x > 0.02) & (x < 0.98)
    ylo = float(np.percentile(sens[interior], 1)) * 1.35
    yhi = float(np.percentile(sens[interior], 99)) * 1.45
    ax.plot(x, sens[:, 0], color="#1b9e77", lw=1.8, label=r"$\partial J/\partial \rho_0$")
    ax.plot(
        x, sens[:, 1], color="#d95f02", lw=1.8, ls="--", label=r"$\partial J/\partial (\rho u)_0$"
    )
    ax.plot(x, sens[:, 2], color="#7570b3", lw=1.8, ls="-.", label=r"$\partial J/\partial E_0$")
    ax.axvline(0.5, color="0.45", ls=":", lw=1.2)
    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(min(ylo, -3.5), max(yhi, 3.5))
    ax.set_xlabel(r"Position $x$")
    ax.set_ylabel(r"Sensitivity $\partial J / \partial U_0$ (per unit $x$)")
    ax.text(
        0.04,
        0.94,
        "(b)",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
    )
    decorate(ax)
    legend(ax, loc="lower left", fontsize=11)

    # --- (c) 8-start L-BFGS-B inversion from final density ---
    ax = axes[1, 0]
    H = d["histories"]
    finals = d["finals"]
    errs = np.max(np.abs(finals - THETA_SOD[None, :]), axis=1)
    cmap = plt.get_cmap("tab10")
    for k in range(H.shape[0]):
        L = H[k, :, 0]
        valid = np.isfinite(L) & (L > 0)
        it = np.arange(1, valid.sum() + 1)
        ax.semilogy(
            it,
            L[valid],
            lw=1.5,
            alpha=0.88,
            color=cmap(k % 10),
            label=f"Start {k + 1}" if k < 4 else None,
        )
    ax.set_xlabel("L-BFGS-B gradient evaluations")
    ax.set_ylabel(r"Density loss $L(\theta)$")
    ax.set_ylim(bottom=max(1e-17, float(np.nanmin(H[:, :, 0][H[:, :, 0] > 0])) * 0.3))
    n_conv = int(np.sum(errs < 1e-5))
    med_err = float(np.median(errs))
    max_err = float(np.max(errs))
    wall = float(d["inversion_wall_s"]) if "inversion_wall_s" in d else 0.0
    ax.text(
        0.04,
        0.06,
        f"(c)  8 cold starts: {n_conv}/8 converged\n"
        rf"median $|\hat{{\theta}}-\theta^*|_\infty = {med_err:.1e}$ (max {max_err:.1e})",
        transform=ax.transAxes,
        fontsize=10.5,
        va="bottom",
        ha="left",
    )
    decorate(ax)

    # --- (d) Forward / JVP / VJP step-cost scaling ---
    ax = axes[1, 1]
    cost_path = cost if (cost and os.path.isfile(cost)) else npz.replace(".npz", "_cost.npy")
    if os.path.isfile(cost_path):
        C = np.load(cost_path)
        nx_c, tf, tj, tg = C[:, 0], C[:, 1], C[:, 2], C[:, 3]
        ax.loglog(nx_c, tf, "o-", color="#1b9e77", lw=2.0, ms=6, label="Forward step")
        ax.loglog(nx_c, tj, "s--", color="#1f77b4", lw=2.0, ms=6, label="Tangent (1 JVP)")
        ax.loglog(
            nx_c, tg, "^-", color="#d95f02", lw=2.0, ms=6.5, label=r"Reverse ($\nabla_\theta J$)"
        )
        ax.set_xlabel(r"Grid size $N_x$")
        ax.set_ylabel("Wall time per step (ms)")
        ax.text(
            0.04,
            0.94,
            f"(d)  At $N_x$ = {int(nx_c[-1]):,}: JVP {tj[-1] / tf[-1]:.2f}x, VJP {tg[-1] / tf[-1]:.2f}x",
            transform=ax.transAxes,
            fontsize=10.5,
            va="top",
            ha="left",
        )
        decorate(ax)
        legend(ax, loc="lower right", fontsize=11)
    else:
        vals = [float(d["ms_forward"]), float(d["ms_grad"]), float(d["ms_jacfwd"])]
        labels = ["Forward", "Reverse\n(grad)", "Forward\n(6 tangents)"]
        bars = ax.bar(labels, vals, color=["#1b9e77", "#d95f02", "#1f77b4"], width=0.55)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v * 1.03,
                f"{v:.1f} ms",
                ha="center",
                va="bottom",
                fontsize=11,
            )
        ax.set_ylabel("250-step wall time (ms)")
        ax.set_ylim(0, max(vals) * 1.2)
        ax.text(
            0.04,
            0.94,
            "(d)",
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            va="top",
            ha="left",
        )
        decorate(ax)

    save(fig, out, also_png=True, close=True)
    print(
        f"wrote {out} (+ .png) | rel_rf={rel_rf:.2e} | med_err={med_err:.2e} | max_err={max_err:.2e} | wall={wall:.1f}s"
    )


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
