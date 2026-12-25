"""The Kelvin-Helmholtz twin experiment: ten Fourier controls of the seed recovered from the late velocity field.

    python -m scripts.examples.autodiff.kh_twin out=kh_twin_luna.npz
    python -m scripts.examples.autodiff.kh_twin nx=256 steps=985 dt=4.06e-4 starts=4 maxiter=60

The setup of astronomix's single-shooting KH reconstruction (Storcks, Thuerey & Buck 2026, arXiv:2607.18176, sec. 6.2), in a
periodic box: rho = 1, a tanh shear layer of jump Delta V = 1 and thickness delta = 0.02 at y = 1/2 (and a second, unperturbed
one at y = 0, since the box is periodic in y), Mach 0.3 (P = 6.67, gamma = 5/3). The control p (5 x 2) seeds the transverse
velocity, v_y = sum_{k=2..6} (a_k cos 2 pi k x + b_k sin 2 pi k x) exp(-((y - 1/2) / w)^2), w = 0.04; the truth p* has 1 % rms of
Delta V; the observation is the velocity field at T = 20 t_g (t_g = delta / Delta V = 0.02); L = 1/2 sum |u - u_obs|^2 dV.

  1. dL/dp at a cold start: jax.grad, jax.jacfwd (ten tangents) and central differences;
  2. L-BFGS-B on jax.value_and_grad from 4 cold starts; IC error ||v_y(p) - v_y(p*)|| / ||v_y(p*)||;
  3. time per gradient and the device peak.

luna-cpp's hand-written derivatives run the same problem (its scripts/examples/kh_twin.py); pass its dt and steps to match.
Parameters: nx, steps, dt (0: Courant 0.4 at the largest signal speed), starts, maxiter, limiter, out.
"""

import sys
import time

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from luna.template_config import Config  # noqa: E402
from luna.setup.hydro import create_solver_distributed  # noqa: E402
from luna.utils.grid_params import GridParams  # noqa: E402

GAMMA, DV, DELTA, MACH, W = 5.0 / 3.0, 1.0, 0.02, 0.3, 0.04
P0 = (DV / MACH) ** 2 / GAMMA
KS = np.arange(2, 7)
T_G = DELTA / DV


def fields(nx):
    c = (np.arange(nx) + 0.5) / nx
    x, y = np.meshgrid(c, c, indexing="ij")
    vx = 0.5 * DV * (np.tanh((y - 0.5) / DELTA) - np.tanh((y - 1.0) / DELTA) - np.tanh(y / DELTA))
    env = np.exp(-(((y - 0.5) / W) ** 2))
    B = np.array([f(2 * np.pi * k * x) * env for k in KS for f in (np.cos, np.sin)])
    return jnp.asarray(vx), jnp.asarray(B)


def truth(seed=0):
    p = np.random.default_rng(1000 + seed).standard_normal(10)
    return p * 0.01 * DV / np.sqrt(np.sum(p**2) / 2)


def timed(f, *a):
    jax.block_until_ready(f(*a))
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*a))
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


def main(nx=256, steps=0, dt=0.0, starts=4, maxiter=60, limiter=1, out="kh_twin_luna.npz"):
    nx, steps, dt, starts, maxiter, limiter = (
        int(nx),
        int(steps),
        float(dt),
        int(starts),
        int(maxiter),
        int(limiter),
    )
    T = 20 * T_G
    if dt <= 0:
        dt_c = 0.4 / nx / (np.sqrt(GAMMA * P0) + 0.5 * DV + 0.05)
        steps = int(np.ceil(T / dt_c))
        dt = T / steps
    cfg = Config(
        SPATIAL_DIMENSION=2,
        Nx=nx,
        Ny=nx,
        Lx=1.0,
        Ly=1.0,
        gamma=GAMMA,
        ORDER=1,
        LIMITER=limiter,
        riemann_solver="hllc",
        BOUNDARY=0,
        test_problem="Kelvin-Helmholtz",
        t_end=T,
        enable_x64=True,
        PLOT_AFTER_SIM=False,
        enable_checkpointing=False,
        hydro_kernel="xla",
    )
    cfg.validate()
    devs = np.asarray(jax.devices()[:1]).reshape(1, 1)
    _, step, _ = create_solver_distributed(cfg, GridParams.from_config(cfg), Mesh(devs, ("x", "y")))
    vx, B = fields(nx)
    dV = 1.0 / nx**2

    def U0(p):
        vy = jnp.tensordot(p, B, axes=1)
        return jnp.stack([jnp.ones_like(vx), vx, vy, P0 / (GAMMA - 1) + 0.5 * (vx**2 + vy**2)])

    def simulate(U):
        body = jax.checkpoint(lambda U, _: (step(U, dt), None))
        return jax.lax.scan(body, U, None, length=steps)[0]

    ps = truth()
    Uf = jax.jit(lambda p: simulate(U0(p)))(jnp.asarray(ps))
    u_obs = Uf[1:3] / Uf[0]

    def loss(p):
        U = simulate(U0(p))
        return 0.5 * dV * jnp.sum((U[1:3] / U[0] - u_obs) ** 2)

    vg = jax.jit(jax.value_and_grad(loss))
    jf = jax.jit(jax.jacfwd(loss))
    fwd = jax.jit(loss)
    print(
        f"LUNA {nx}^2 on {jax.devices()[0].device_kind}: T = {T}, dt = {dt:.4e} ({steps} steps), LIMITER {limiter}",
        flush=True,
    )
    res = dict(n=nx, steps=steps, dt=dt, p_true=ps, device=str(jax.devices()[0].device_kind))
    # 1. gradient checks
    p0 = np.random.default_rng(0).normal(0, 0.01, 10)
    L0, g = vg(jnp.asarray(p0))
    g = np.asarray(g)
    g_fwd = np.asarray(jf(jnp.asarray(p0)))
    h = 1e-7
    g_fd = np.array(
        [
            (float(fwd(jnp.asarray(p0 + h * e))) - float(fwd(jnp.asarray(p0 - h * e)))) / (2 * h)
            for e in np.eye(10)
        ]
    )
    res.update(p0=p0, L0=float(L0), g_adjoint=g, g_tangent=g_fwd, g_fd=g_fd)
    res["ms_forward"] = timed(fwd, jnp.asarray(p0))
    res["ms_grad"] = timed(vg, jnp.asarray(p0))
    res["ms_jacfwd"] = timed(jf, jnp.asarray(p0))
    res["peak_bytes"] = int((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0))
    sc = np.linalg.norm(g)
    print(
        f"L(p0) = {float(L0):.6e}; ||grad - jacfwd|| / ||g|| = {np.linalg.norm(g - g_fwd) / sc:.2e}, "
        f"||grad - FD|| / ||g|| = {np.linalg.norm(g - g_fd) / sc:.2e}"
    )
    print(
        f"ms: forward {res['ms_forward']:.0f}, value_and_grad {res['ms_grad']:.0f}, jacfwd (ten tangents) {res['ms_jacfwd']:.0f}; "
        f"device peak {res['peak_bytes'] / 2**20:.0f} MiB ({res['peak_bytes'] / nx**2:.0f} B/cell)",
        flush=True,
    )
    # 2. the inversion
    hists, finals = [], []
    t0 = time.perf_counter()
    for s in range(starts):
        start = np.random.default_rng(s).normal(0, 0.01, 10)
        hist = []

        def f(p):
            L, gg = vg(jnp.asarray(p))
            hist.append((float(L), np.linalg.norm(p - ps) / np.linalg.norm(ps)))
            return float(L), np.asarray(gg)

        r = minimize(
            f,
            start,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=maxiter, ftol=1e-16, gtol=1e-14),
        )
        hists.append(np.array(hist))
        finals.append(r.x)
        print(
            f"  start {s}: L {hist[0][0]:.3e} -> {hist[-1][0]:.3e}, IC error {hist[0][1]:.3f} -> {hist[-1][1]:.2e}, "
            f"{len(hist)} gradients",
            flush=True,
        )
    res["inversion_wall_s"] = time.perf_counter() - t0
    H = np.full((starts, max(len(h) for h in hists), 2), np.nan)
    for k, hh in enumerate(hists):
        H[k, : len(hh)] = hh
    res.update(
        histories=H,
        finals=np.array(finals),
        rho_true=np.asarray(Uf[0]),
        rho_rec=np.asarray(jax.jit(lambda p: simulate(U0(p)))(jnp.asarray(finals[0]))[0]),
    )
    np.savez(out, **res)
    print(f"wrote {out}; inversion {res['inversion_wall_s']:.0f} s")


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
