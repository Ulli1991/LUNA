"""Publication 3D Solver-in-the-Loop figures for the LUNA code paper:
  - code_paper_figs/autodiff_sil3d_slices.{pdf,png}
  - code_paper_figs/autodiff_sil3d_stats_time.{pdf,png}

Usage:
    python tools/plot_sil3d_paper.py /ptmp/uli/luna-paper-out/sil3d/run_m5_s7_128/eval_n1450.pkl code_paper_figs
"""

import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

from scripts.validation.plots._plotkit import mpl, save  # noqa: E402
from tools.sil3d import S_BINS  # noqa: E402

COLORS = {"reference": "k", "coarse": "#d95f02", "sil": "#1b9e77", "offline": "#7570b3"}
PRETTY = {
    "reference": r"Reference ($512^3 \to 128^3$)",
    "coarse": r"Uncorrected ($128^3$)",
    "sil": r"SiL ($K=128$ unrolled)",
    "offline": r"Offline ($K=1$)",
}


def _kind(name):
    if name in ("reference", "coarse"):
        return name
    return "offline" if "offline" in name else "sil"


def _mean(rows, key, n_from):
    xs = [r[key] for r in rows if r.get("ok", True) and key in r and r["n"] >= n_from]
    return np.mean(xs, axis=0) if xs else None


def make_figures(pkl_path, out_dir, t_from=1.0, k_train=128):
    plt = mpl(style=True)
    from luna.utils.figstyle import decorate
    import matplotlib.gridspec as gridspec

    with open(pkl_path, "rb") as fh:
        d = pickle.load(fh)
    meta, res = d["meta"], d["res"]
    n0 = d["n0"]
    n_from = n0 + int(round(float(t_from) * meta["t_turn"] / meta["dtc"]))

    # Order: reference, coarse, sil, offline
    ordered = ["reference"]
    for want in ("coarse", "sil", "offline"):
        for k in res:
            if _kind(k) == want and k not in ordered:
                ordered.append(k)

    # --- Figure A: Mid-plane ln(rho/rho_0) slices at last common finite snapshot ---
    ref_map = {r["n"]: r for r in res["reference"]}
    common = sorted(
        set.intersection(
            *[{r["n"] for r in res[k] if "slice" in r and r.get("ok", True)} for k in ordered]
        )
    )
    n_sl = common[-1]
    t_sl = (n_sl - n0) * meta["dtc"] / meta["t_turn"]

    fig = plt.figure(figsize=(16.2, 4.1))
    gs = gridspec.GridSpec(
        1, len(ordered) + 1, width_ratios=[1] * len(ordered) + [0.045], wspace=0.06
    )
    letters = "abcd"
    im = None
    for idx, name in enumerate(ordered):
        ax = fig.add_subplot(gs[0, idx])
        r = ref_map[n_sl] if name == "reference" else next(r for r in res[name] if r["n"] == n_sl)
        im = ax.imshow(
            r["slice"].T, origin="lower", extent=[0, 1, 0, 1], cmap="magma", vmin=-4.0, vmax=4.0
        )
        ax.set_xticks([])
        ax.set_yticks([])
        kind = _kind(name)
        ax.text(
            0.04,
            0.94,
            f"({letters[idx]}) {PRETTY[kind]}",
            color="white",
            fontsize=11,
            fontweight="bold",
            transform=ax.transAxes,
            va="top",
            ha="left",
        )
        if idx == 0:
            ax.text(
                0.04,
                0.06,
                rf"$t - t_0 = {t_sl:.2f}\,t_{{\rm turn}}$",
                color="white",
                fontsize=10.5,
                transform=ax.transAxes,
                va="bottom",
                ha="left",
            )
    cax = fig.add_subplot(gs[0, -1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$s = \ln(\rho / \rho_0)$", fontsize=12)
    save(fig, os.path.join(out_dir, "autodiff_sil3d_slices.pdf"), also_png=True, close=True)
    print(f"wrote {out_dir}/autodiff_sil3d_slices.pdf (+.png) at n={n_sl} (dt={t_sl:.2f} t_turn)")

    # --- Figure B: 2-row combined Stats (top, 4 panels) + Time evolution (bottom, 3 panels) ---
    fig = plt.figure(figsize=(17.6, 8.5))
    outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.35)
    gs_s = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.36)
    gs_t = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.34)
    ax_s = [fig.add_subplot(gs_s[0, j]) for j in range(4)]
    ax_t = [fig.add_subplot(gs_t[0, j]) for j in range(3)]

    for name in ordered:
        kind = _kind(name)
        rows = res[name]
        col = COLORS[kind]
        lab = PRETTY[kind]
        ls = "-" if kind in ("reference", "sil") else ("--" if kind == "coarse" else "-.")
        lw = 2.1 if kind in ("reference", "sil") else 1.8

        pr, pv, pdf, sf = (_mean(rows, k, n_from) for k in ("Prho", "Pv", "pdf", "sf"))
        if pr is not None:
            k_arr = np.arange(1, len(pr) + 1)
            ax_s[0].loglog(k_arr, pr, ls, color=col, lw=lw, label=lab)
            ax_s[1].loglog(k_arr, pv * k_arr**2, ls, color=col, lw=lw, label=lab)
            sc = 0.5 * (S_BINS[1:] + S_BINS[:-1])
            ax_s[2].semilogy(sc, np.maximum(pdf, 1e-8), ls, color=col, lw=lw, label=lab)
            lags = [r for r in rows if "lags" in r][0]["lags"]
            ax_s[3].loglog(lags / meta["nc"], sf[1], ls, color=col, lw=lw, label=lab)

        ok = [r for r in rows if r.get("ok", True) and "mach" in r and np.isfinite(r["mach"])]
        if ok:
            tt = (np.array([r["n"] for r in ok]) - n0) * meta["dtc"] / meta["t_turn"]
            ax_t[0].plot(tt, [r["mach"] for r in ok], ls, color=col, lw=lw, label=lab)
            ax_t[1].plot(tt, [r["sigma_s"] for r in ok], ls, color=col, lw=lw, label=lab)
            er = [r for r in ok if "err" in r and r["err"] is not None and r["err"][0] > 0]
            if er:
                tt_e = (np.array([r["n"] for r in er]) - n0) * meta["dtc"] / meta["t_turn"]
                ax_t[2].semilogy(tt_e, [r["err"][0] for r in er], ls, color=col, lw=lw, label=lab)

    ax_s[0].set(xlabel=r"$k\,L / 2\pi$", ylabel=r"$P_\rho(k)$")
    ax_s[1].set(xlabel=r"$k\,L / 2\pi$", ylabel=r"$k^2 P_v(k)$")
    ax_s[2].set(xlabel=r"$s = \ln(\rho/\rho_0)$", ylabel="PDF", ylim=(1e-5, 1.0), xlim=(-8.0, 5.5))
    ax_s[3].set(xlabel=r"$\ell / L$", ylabel=r"$S_2(\ell)$")

    t_hor = float(k_train) * meta["dtc"] / meta["t_turn"]
    for a in ax_t:
        a.axvline(t_hor, color="0.45", ls=":", lw=1.4)
    ax_t[0].set(xlabel=r"$(t - t_0) / t_{\rm turn}$", ylabel=r"$\mathcal{M}_{\rm rms}$")
    ax_t[1].set(xlabel=r"$(t - t_0) / t_{\rm turn}$", ylabel=r"$\sigma_s$")
    ax_t[2].set(
        xlabel=r"$(t - t_0) / t_{\rm turn}$", ylabel=r"$\langle (s - s_{\rm ref})^2 \rangle$"
    )

    for idx, a in enumerate(ax_s):
        decorate(a)
        a.text(
            0.05,
            0.07,
            f"({chr(ord('a') + idx)})",
            transform=a.transAxes,
            fontsize=11,
            fontweight="bold",
        )
    for idx, a in enumerate(ax_t):
        decorate(a)
        a.text(
            0.04,
            0.92,
            f"({chr(ord('e') + idx)})",
            transform=a.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
        )

    ax_t[0].legend(loc="lower right", frameon=False, fontsize=10.5)
    save(fig, os.path.join(out_dir, "autodiff_sil3d_stats_time.pdf"), also_png=True, close=True)
    print(f"wrote {out_dir}/autodiff_sil3d_stats_time.pdf (+.png)")


if __name__ == "__main__":
    make_figures(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "code_paper_figs")
