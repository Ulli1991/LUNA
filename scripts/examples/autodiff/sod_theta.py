"""Sod's six parameters: gradient checks, a sensitivity map and an inverse problem, forward and reverse mode.

    python -m scripts.examples.autodiff.sod_theta out=sod_theta_luna.npz
    python -m scripts.examples.autodiff.sod_theta nx=200 limiter=0 n_steps=250 dt=8e-4

theta = (rho_L, P_L, u_L, rho_R, P_R, u_R) sets a shock tube on [0, 1] (interface at 0.5, outflow walls, gamma = 5/3); the
production 1D step runs n_steps fixed steps of dt (to t = 0.2), the setup of astronomix's shock-tube sensitivity test
(Storcks, Thuerey & Buck 2026, arXiv:2607.18176, sec. 5.2). The script:

  1. dJ/dtheta of J = 1/2 int (rho^2 + v^2 + P^2) dx at t, by jax.grad (reverse) and jax.jacfwd (six tangents);
  2. the finite-difference sweep, h = 1e-2 .. 1e-8: ||g - g_FD|| / ||g|| against central and against the closer one-sided
     difference per parameter (a limiter or Riemann switch makes the step piecewise differentiable; the closer side is the
     certificate there);
  3. the sensitivity map dJ/dU0 per cell, by one jax.grad in the initial state;
  4. the inverse problem: theta from the final density alone, L = 1/2 int (rho - rho_obs)^2 dx, L-BFGS-B on jax.value_and_grad
     from 8 seeded starts;
  5. time and device peak memory per gradient (after the compile, median of 5).

luna-cpp's hand-written tangent and adjoint run the same problem (its scripts/examples/sod_theta.py); the two npz files compare
entry by entry. Parameters: nx, limiter (0 minmod, 1 MC, 2 van Leer), n_steps, dt, out; cost_sizes=200,16384,... times a
forward step, a tangent step and a gradient step at each N instead (20 steps, the N = 200 run's CFL).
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

THETA_SOD = np.array([1.0, 1.0, 0.0, 0.125, 0.1, 0.0])
NAMES = ["rho_L", "P_L", "u_L", "rho_R", "P_R", "u_R"]
HS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
GAMMA = 5.0 / 3.0


def build(nx, limiter, n_steps, dt):
    """simulate(U0) -> U after n_steps fixed steps; U0(theta); the objectives."""
    cfg = Config(
        SPATIAL_DIMENSION=1,
        Nx=nx,
        Lx=1.0,
        gamma=GAMMA,
        ORDER=1,
        LIMITER=limiter,
        riemann_solver="hllc",
        BOUNDARY=1,
        test_problem="Sod-Shock",
        t_end=n_steps * dt,
        enable_x64=True,
        PLOT_AFTER_SIM=False,
        enable_checkpointing=False,
        hydro_kernel="xla",
        allow_first_order_faces=True,
    )
    cfg.validate()
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("x",))
    _, step, _ = create_solver_distributed(cfg, GridParams.from_config(cfg), mesh)
    x = (np.arange(nx) + 0.5) / nx
    left = jnp.asarray(x < 0.5)
    dx = 1.0 / nx

    def U0(theta):
        r = jnp.where(left, theta[0], theta[3])
        P = jnp.where(left, theta[1], theta[4])
        u = jnp.where(left, theta[2], theta[5])
        return jnp.stack([r, r * u, P / (GAMMA - 1.0) + 0.5 * r * u * u])

    def simulate(U):
        body = jax.checkpoint(lambda U, _: (step(U, dt), None))
        return jax.lax.scan(body, U, None, length=n_steps)[0]

    def J_of_U(U):
        r = U[0]
        v = U[1] / r
        P = (GAMMA - 1.0) * (U[2] - 0.5 * r * v * v)
        return 0.5 * jnp.sum(r * r + v * v + P * P) * dx

    def L_of_U(U, rho_obs):
        return 0.5 * jnp.sum((U[0] - rho_obs) ** 2) * dx

    return x, dx, U0, simulate, J_of_U, L_of_U


def timed(f, *a):
    """Median of 5 wall times (ms) of f(*a) after one call (the compile)."""
    jax.block_until_ready(f(*a))
    t = []
    for _ in range(5):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*a))
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


def peak_bytes():
    s = jax.devices()[0].memory_stats() or {}
    return int(s.get("peak_bytes_in_use", 0))


def cost(sizes, limiter, n_steps=20):
    """Per step: forward, one tangent (jax.jvp) and the gradient (jax.grad) at each N; dt at the N = 200 run's CFL. Device peak."""
    rows = []
    for nx in sizes:
        dt = 8e-4 * 200.0 / nx
        x, dx, U0, simulate, J_of_U, _ = build(nx, limiter, n_steps, dt)
        th0 = jnp.asarray(THETA_SOD)
        f = jax.jit(lambda th: J_of_U(simulate(U0(th))))
        e = jnp.zeros(6).at[0].set(1.0)
        jvp = jax.jit(lambda th: jax.jvp(lambda t: J_of_U(simulate(U0(t))), (th,), (e,)))
        g = jax.jit(jax.grad(lambda th: J_of_U(simulate(U0(th)))))
        tf, tj, tg = timed(f, th0) / n_steps, timed(jvp, th0) / n_steps, timed(g, th0) / n_steps
        rows.append((nx, tf, tj, tg, peak_bytes()))
        print(
            f"cost n {nx}: forward step {tf:.4f} ms ({nx / tf * 1e-6:.3f} G cell updates/s), tangent step {tj:.4f} ms "
            f"({tj / tf:.2f}x), gradient step {tg:.4f} ms ({tg / tf:.2f}x); device peak so far {rows[-1][4] / 2**20:.0f} MiB",
            flush=True,
        )
    return np.array(rows)


def main(nx=200, limiter=0, n_steps=250, dt=8e-4, out="sod_theta_luna.npz", cost_sizes=""):
    nx, limiter, n_steps, dt = int(nx), int(limiter), int(n_steps), float(dt)
    if cost_sizes:
        np.save(
            out.replace(".npz", "_cost.npy"), cost([int(s) for s in cost_sizes.split(",")], limiter)
        )
        return
    x, dx, U0, simulate, J_of_U, L_of_U = build(nx, limiter, n_steps, dt)
    J = jax.jit(lambda th: J_of_U(simulate(U0(th))))
    grad = jax.jit(jax.grad(lambda th: J_of_U(simulate(U0(th)))))
    jacfwd = jax.jit(jax.jacfwd(lambda th: J_of_U(simulate(U0(th)))))
    th0 = jnp.asarray(THETA_SOD)
    r = {}
    # 1. the gradient, both modes; time and memory per gradient
    J0, g_rev, g_fwd = float(J(th0)), np.asarray(grad(th0)), np.asarray(jacfwd(th0))
    r.update(J=J0, g_adjoint=g_rev, g_tangent=g_fwd, device=str(jax.devices()[0].device_kind))
    r["ms_forward"] = timed(J, th0)
    p0 = peak_bytes()
    r["ms_grad"] = timed(grad, th0)
    r["ms_jacfwd"] = timed(jacfwd, th0)
    r["peak_bytes"] = peak_bytes()
    print(f"J = {J0:.15e} on {r['device']}")
    for k in range(6):
        print(f"  dJ/d{NAMES[k]:6s} grad {g_rev[k]: .15e}  jacfwd {g_fwd[k]: .15e}")
    print(f"grad against jacfwd: {np.max(np.abs(g_rev - g_fwd)) / np.max(np.abs(g_rev)):.2e}")
    print(
        f"ms: forward {r['ms_forward']:.2f}, grad {r['ms_grad']:.2f}, jacfwd (6 tangents) {r['ms_jacfwd']:.2f}; "
        f"device peak {r['peak_bytes'] / 2**20:.1f} MiB (before the gradients {p0 / 2**20:.1f})"
    )
    # 2. the FD sweep
    J0n = float(J(th0))
    central, onesided = [], []
    for h in HS:
        gc, go = np.zeros(6), np.zeros(6)
        for k in range(6):
            e = np.zeros(6)
            e[k] = h
            Jp, Jm = float(J(th0 + e)), float(J(th0 - e))
            gc[k] = (Jp - Jm) / (2 * h)
            f, b = (Jp - J0n) / h, (J0n - Jm) / h
            go[k] = f if abs(f - g_rev[k]) < abs(b - g_rev[k]) else b
        central.append(np.linalg.norm(g_rev - gc) / np.linalg.norm(g_rev))
        onesided.append(np.linalg.norm(g_rev - go) / np.linalg.norm(g_rev))
        print(f"  h {h:.0e}: central {central[-1]:.2e}, closer one-sided {onesided[-1]:.2e}")
    r.update(hs=np.array(HS), fd_central=np.array(central), fd_onesided=np.array(onesided))
    # 3. the sensitivity map, per unit length (dJ/dU0 / dx)
    U_init = U0(th0)
    Uf = jax.jit(simulate)(U_init)
    r["dJdU0"] = np.asarray(jax.jit(jax.grad(lambda U: J_of_U(simulate(U))))(U_init)).T / dx
    # the map again at Sod + 1e-3 sin(2.3 i + v) (|U0| + 1): no cell exactly flat (minmod has no derivative at a flat cell)
    i, w = np.arange(nx)[None, :], np.arange(3)[:, None]
    U_noisy = U_init + 1e-3 * jnp.asarray(np.sin(2.3 * i + w)) * (jnp.abs(U_init) + 1.0)
    r["J_noisy"] = float(jax.jit(lambda U: J_of_U(simulate(U)))(U_noisy))
    r["dJdU0_noisy"] = np.asarray(jax.jit(jax.grad(lambda U: J_of_U(simulate(U))))(U_noisy)).T / dx
    rho, v = np.asarray(Uf[0]), np.asarray(Uf[1] / Uf[0])
    r.update(x=x, rho=rho, u=v, P=(GAMMA - 1.0) * (np.asarray(Uf[2]) - 0.5 * rho * v * v))
    # 4. the inverse problem
    rho_obs = Uf[0]
    vg = jax.jit(jax.value_and_grad(lambda th: L_of_U(simulate(U0(th)), rho_obs)))
    rng = np.random.default_rng(1)
    S = []
    for _ in range(8):
        t = THETA_SOD.copy()
        for k in (0, 1, 3, 4):
            t[k] *= np.exp(0.4 * rng.standard_normal())
        t[2] += 0.2 * rng.standard_normal()
        t[5] += 0.2 * rng.standard_normal()
        S.append(t)
    S = np.array(S)
    bounds = [(1e-3, None), (1e-3, None), (None, None), (1e-3, None), (1e-3, None), (None, None)]
    finals, hists = [], []
    t0 = time.perf_counter()
    for s in S:
        hist = []

        def f(t):
            L, g = vg(jnp.asarray(t))
            hist.append((float(L), *t))
            return float(L), np.asarray(g)

        res = minimize(
            f,
            s,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=300, maxfun=1200, ftol=1e-16, gtol=1e-14),
        )
        finals.append(res.x)
        hists.append(np.array(hist))
        print(
            f"  start {np.array2string(s, precision=3)} -> {np.array2string(res.x, precision=6)}, L {hist[-1][0]:.2e}, "
            f"|theta - true| {np.max(np.abs(res.x - THETA_SOD)):.2e}, {len(hist)} gradients"
        )
    r.update(
        starts=S,
        finals=np.array(finals),
        inversion_wall_s=time.perf_counter() - t0,
        gradients=np.array([len(h) for h in hists]),
    )
    H = np.full((len(hists), max(len(h) for h in hists), 7), np.nan)
    for k, h in enumerate(hists):
        H[k, : len(h)] = h
    r["histories"] = H
    np.savez(out, **r)
    print(
        f"wrote {out}; inversion wall {r['inversion_wall_s']:.1f} s for {int(r['gradients'].sum())} gradients"
    )


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
