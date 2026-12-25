"""Field-level inference: the whole initial velocity field, optimised by reverse-mode AD so the column density at t_end shows a
picture.

    python -m scripts.examples.autodiff.field_inference out=field_inference_luna.npz
    python -m scripts.examples.autodiff.field_inference nx=32 steps=0 dt=0 iters=150 lr=0.05 word=LUNA

After astronomix's field-level inference example (Storcks, Thuerey & Buck 2026, arXiv:2607.18176 sec. 6.3, and its docs notebook:
32^3, 3 x 32^3 = 98 304 velocity controls, Adam lr 0.05, 150 iterations). Here, in code units: periodic unit box, rho = 1,
P = 1/gamma (c_s = 1), gamma = 5/3; the starting velocity is a random field of wavenumbers 1 <= |k| <= 2 (numpy default_rng(7))
at rms Mach 3.5, standing in for their driven turbulence; density and pressure stay fixed, the velocity is the control;
t_end = L / (2 v_rms); the column density sum_z rho dz is compared with a rendered word mapped to [1, 1.01] and normalised to the
box's mass (mean column 1), by the mean squared error; Adam on jax.value_and_grad. luna-cpp's hand-written adjoint runs the same
problem (its scripts/examples/field_inference.py, the same start and target); pass its dt and steps to match.
Parameters: nx, steps and dt (0: 0.9 of LUNA's CFL dt at the start), iters, lr, limiter, word, out.
"""

import sys
import time

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from luna.template_config import Config  # noqa: E402
from luna.setup.hydro import create_solver_distributed  # noqa: E402
from luna.utils.grid_params import GridParams  # noqa: E402

GAMMA, MACH = 5.0 / 3.0, 3.5


def velocity(n, seed=7):
    """Each component: white noise band-passed to 1 <= |k| <= 2, then all scaled to rms Mach MACH (c_s = 1)."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    K = np.sqrt(sum(g**2 for g in np.meshgrid(k, k, k, indexing="ij")))
    mask = (K >= 1) & (K <= 2)
    v = np.array(
        [np.real(np.fft.ifftn(np.fft.fftn(rng.standard_normal((n,) * 3)) * mask)) for _ in range(3)]
    )
    return v * MACH / np.sqrt(np.mean(np.sum(v**2, axis=0)))


def render(n, text):
    """The word in white on black, 400 px square, resized to n (linear, scipy), in [0, 1]; [i_x, i_y] order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import zoom

    fig = plt.figure(figsize=(4, 4), dpi=100)
    fig.patch.set_facecolor("black")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("black")
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        color="white",
        fontsize=260.0 / max(1, len(text)),
        fontweight="bold",
        transform=ax.transAxes,
    )
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., 0].astype(np.float64) / 255.0
    plt.close(fig)
    return np.clip(zoom(img, n / img.shape[0], order=1), 0, 1)[::-1].T


def main(
    nx=32,
    steps=0,
    dt=0.0,
    iters=150,
    lr=0.05,
    limiter=1,
    word="LUNA",
    out="field_inference_luna.npz",
):
    nx, steps, dt, iters, lr, limiter = (
        int(nx),
        int(steps),
        float(dt),
        int(iters),
        float(lr),
        int(limiter),
    )
    t_end = 0.5 / MACH
    cfg = Config(
        SPATIAL_DIMENSION=3,
        Nx=nx,
        Ny=nx,
        Nz=nx,
        Lx=1.0,
        Ly=1.0,
        Lz=1.0,
        gamma=GAMMA,
        ORDER=1,
        LIMITER=limiter,
        riemann_solver="hllc",
        BOUNDARY=0,
        test_problem="Sedov-Blast-3D",
        t_end=t_end,
        enable_x64=True,
        PLOT_AFTER_SIM=False,
        enable_checkpointing=False,
        hydro_kernel="xla",
        allow_first_order_faces=True,
    )
    cfg.validate()
    devs = np.asarray(jax.devices()[:1]).reshape(1, 1, 1)
    compute_dt, step, _ = create_solver_distributed(
        cfg, GridParams.from_config(cfg), Mesh(devs, ("x", "y", "z"))
    )
    P0 = 1.0 / GAMMA
    v0 = jnp.asarray(velocity(nx))

    def U0(v):
        return jnp.concatenate(
            [
                jnp.ones((1,) + v.shape[1:]),
                v,
                (P0 / (GAMMA - 1) + 0.5 * jnp.sum(v**2, axis=0))[None],
            ]
        )

    if dt <= 0:
        dt0 = 0.9 * float(compute_dt(U0(v0)))
        steps = int(np.ceil(t_end / dt0))
        dt = t_end / steps
    tgt = 1.0 + 0.01 * render(nx, word)
    tgt = jnp.asarray(tgt / tgt.mean())

    def simulate(U):
        body = jax.checkpoint(lambda U, _: (step(U, dt), None))
        return jax.lax.scan(body, U, None, length=steps)[0]

    def loss(v):
        return jnp.mean((simulate(U0(v))[0].mean(axis=-1) - tgt) ** 2)

    vg = jax.jit(jax.value_and_grad(loss))
    print(
        f"LUNA 3D {nx}^3 on {jax.devices()[0].device_kind}: {3 * nx**3} velocity controls, t_end {t_end:.4f}, {steps} steps of "
        f"dt {dt:.4e}",
        flush=True,
    )
    L0, g0 = vg(v0)
    rng = np.random.default_rng(3)
    checks = []
    for _ in range(3):
        idx = tuple(int(i) for i in rng.integers(0, nx, 4) % np.array([3, nx, nx, nx]))
        h = 1e-6
        f = jax.jit(loss)
        checks.append(
            (float(g0[idx]), (float(f(v0.at[idx].add(h))) - float(f(v0.at[idx].add(-h)))) / (2 * h))
        )
    checks = np.array(checks)
    print(
        f"L0 {float(L0):.4e}; gradient against central differences at 3 entries: "
        f"{np.array2string(np.abs(checks[:, 0] - checks[:, 1]) / np.abs(checks[:, 1]), precision=2)} relative",
        flush=True,
    )
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(vg(v0))
        t.append((time.perf_counter() - t0) * 1e3)
    v, m, s = v0, jnp.zeros_like(v0), jnp.zeros_like(v0)
    losses, best = [], (np.inf, v0)
    t0 = time.perf_counter()
    for it in range(iters):
        L, g = vg(v)
        L = float(L)
        losses.append(L)
        if L < best[0]:
            best = (L, v)
        m = 0.9 * m + 0.1 * g
        s = 0.999 * s + 0.001 * g * g
        v = v - lr * (m / (1 - 0.9 ** (it + 1))) / (jnp.sqrt(s / (1 - 0.999 ** (it + 1))) + 1e-8)
        if it % 15 == 0 or it == iters - 1:
            print(f"  it {it:4d}  L = {L:.4e}", flush=True)
    wall = time.perf_counter() - t0
    peak = int((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0))
    col = np.asarray(jax.jit(lambda v: simulate(U0(v))[0].mean(axis=-1))(best[1]))
    np.savez(
        out,
        losses=np.array(losses),
        v0=np.asarray(v0),
        v_best=np.asarray(best[1]),
        column=col,
        target=np.asarray(tgt),
        ms_grad=float(np.median(t)),
        wall_s=wall,
        peak_bytes=peak,
        checks=checks,
        n=nx,
        steps=steps,
        dt=dt,
        device=str(jax.devices()[0].device_kind),
    )
    print(
        f"wrote {out}: L {losses[0]:.3e} -> best {best[0]:.3e} in {iters} iterations, {wall:.0f} s; value_and_grad "
        f"{np.median(t):.0f} ms; device peak {peak / 2**20:.0f} MiB ({peak / nx**3:.0f} B/cell)"
    )


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
