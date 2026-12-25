"""Yee's isentropic vortex, steady, to t = 10: L1 of rho, v, P against the exact solution.

    python -m scripts.validation.runs.yee_vortex_run nx=256 limiter=1
    python -m scripts.validation.runs.yee_vortex_run nx=128 dim=3 hydro_kernel=pallas write_snapshots=0

Parameters: nx, dim (2: [-5, 5]^2; 3: 10 x 10 x 2.5, nx x nx x nx/4 cells), limiter, riemann, t_end, vx, vy
(a uniform flow), quad (Gauss-Legendre points per axis of the IC and of the exact averages; 1 samples the centre).
"""

from dataclasses import replace

import numpy as np

from luna.ic_generation import yee_vortex
from luna.setup.cli import script_main
from luna.template_config import Config

_RUN = {}  # the config, for report


def plane(U, ndim):
    """The (rho, mx, my, E) plane of a 2D or extruded 3D state (the mean over z)."""
    U = np.asarray(U)
    return U if ndim == 2 else np.stack([U[0], U[1], U[2], U[4]]).mean(axis=-1)


def fields(U, gamma):
    """rho, vx, vy, P of a (rho, mx, my, E) plane."""
    rho, vx, vy = U[0], U[1] / U[0], U[2] / U[0]
    return rho, vx, vy, (gamma - 1.0) * (U[3] - 0.5 * rho * (vx * vx + vy * vy))


def l1(W, ref):
    """L1 of rho, |v|, P between primitive tuples, each a mean over equal cells (the vector norm for v)."""
    return (
        float(np.mean(np.abs(W[0] - ref[0]))),
        float(np.mean(np.hypot(W[1] - ref[1], W[2] - ref[2]))),
        float(np.mean(np.abs(W[3] - ref[3]))),
    )


def errors(U, cfg, t):
    """L1 (rho, v, P) of U's plane against the exact cell averages at t, and against the point value at each centre."""
    W = fields(plane(U, cfg.SPATIAL_DIMENSION), cfg.gamma)
    avg = fields(np.asarray(yee_vortex.cell_averages(cfg, t)), cfg.gamma)
    point = fields(
        np.asarray(yee_vortex.cell_averages(replace(cfg, problem=replace(cfg.problem, quad=1)), t)),
        cfg.gamma,
    )
    return l1(W, avg), l1(W, point)


def config(nx=256, dim=2, limiter=1, riemann="hllc", t_end=10.0, vx=0.0, vy=0.0, quad=8):
    print(
        f"Yee vortex {dim}D: Nx={nx}, t_end={t_end}, LIMITER={limiter}, riemann={riemann}, v=({vx}, {vy}), quad={quad}"
    )
    cfg = replace(
        Config(),
        test_problem=f"Yee-Vortex-{dim}D",
        SPATIAL_DIMENSION=dim,
        BOUNDARY=0,
        Nx=nx,
        Ny=nx,
        Lx=10.0,
        Ly=10.0,
        gamma=1.4,
        ORDER=1,
        LIMITER=limiter,
        riemann_solver=riemann,
        t_end=t_end,
        time_bet_snaps=t_end,
        problem=yee_vortex.Params(vx=vx, vy=vy, quad=quad),
        PLOT_AFTER_SIM=False,
        enable_x64=True,
        output_dir=f"snapshots/yee_{dim}d_Nx{nx}_L{limiter}_{riemann}",
        clear_output_dir=True,
    )
    _RUN["cfg"] = replace(cfg, **yee_vortex.transverse(cfg)) if dim == 3 else cfg
    return _RUN["cfg"]


def report(res):
    avg, point = errors(res.extra["U"], _RUN["cfg"], res.t)
    print(
        f"L1 rho, v, P: against cell averages {avg[0]:.4e} {avg[1]:.4e} {avg[2]:.4e}; "
        f"against centre values {point[0]:.4e} {point[1]:.4e} {point[2]:.4e}"
    )


if __name__ == "__main__":
    script_main(config, report=report)
