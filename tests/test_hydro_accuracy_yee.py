"""Yee's isentropic vortex at rest (Yee, Sandham & Djomehri 1999): IC exactness, L1 of rho, v, P and order at t = 10.

The registered problem, a steady state; `test_hydro_hard_vortex.py` advects the same vortex."""

from dataclasses import replace

import numpy as np
import pytest

from luna.ic_generation import yee_vortex
from luna.ic_generation.ic import initial_conditions, resolve
from scripts.validation.runs.yee_vortex_run import fields, plane
from tests._helpers import accuracy_cfg, check, evolve, gpu_only
from tests.test_hydro_hard_vortex import vortex_avg

G, L = 1.4, 10.0
LIMITERS = {"minmod": 0, "mc": 1, "vanleer": 2}


def cfg_of(n, dim=2, limiter=1, **par):
    """The vortex on nx = n cells: [0, 10)^2, or the 10 x 10 x 2.5 slab of n x n x n/4."""
    cfg = accuracy_cfg(
        test_problem=f"Yee-Vortex-{dim}D",
        SPATIAL_DIMENSION=dim,
        Nx=n,
        Ny=n,
        Lx=L,
        Ly=L,
        BOUNDARY=0,
        gamma=G,
        LIMITER=limiter,
        problem=yee_vortex.Params(**par),
        t_end=10.0,
    )
    return resolve(cfg)


def errors(n, dim=2, limiter=1):
    """{var: (L1, L2, Linf)} at t = 10 against the exact cell averages (conservation checked), and the end state."""
    cfg = cfg_of(n, dim, limiter)
    U0 = np.asarray(initial_conditions(cfg))
    U, _ = evolve(cfg, U0, 10.0)
    W, ex = fields(plane(U, dim), G), fields(plane(U0, dim), G)
    diff = dict(
        rho=np.abs(W[0] - ex[0]), v=np.hypot(W[1] - ex[1], W[2] - ex[2]), P=np.abs(W[3] - ex[3])
    )
    return {
        k: (float(e.mean()), float(np.sqrt((e * e).mean())), float(e.max()))
        for k, e in diff.items()
    }, U


def test_exact_state():
    """Centre samples are Yee's eqs. 3.1-3.2 in the box centred on the vortex, and p = rho^gamma."""
    n = 32
    U = np.asarray(initial_conditions(cfg_of(n, quad=1)))
    x = (np.arange(n) + 0.5) * L / n - 0.5 * L
    X, Y = np.meshgrid(x, x, indexing="ij")
    T = 1.0 - 0.4 * 25.0 / (8.0 * G * np.pi**2) * np.exp(1.0 - X * X - Y * Y)
    w = 5.0 / (2.0 * np.pi) * np.exp(0.5 * (1.0 - X * X - Y * Y))
    rho = T**2.5
    assert np.abs(U[0] / rho - 1.0).max() < 1e-14
    assert max(np.abs(U[1] / rho + w * Y).max(), np.abs(U[2] / rho - w * X).max()) < 1e-14
    assert np.abs(fields(U, G)[3] / rho**G - 1.0).max() < 1e-13


def test_steady():
    """dp/dr = rho v^2 / r from the state itself: the exact solution is the initial condition."""
    r, h = np.linspace(0.2, 4.0, 39), 1e-4
    rho, _, v, p = (np.asarray(f) for f in yee_vortex.primitives(r, 0.0 * r, G, 5.0))
    p_hi, p_lo = (np.asarray(yee_vortex.primitives(r + s, 0.0 * r, G, 5.0)[3]) for s in (h, -h))
    assert np.abs((p_hi - p_lo) / (2.0 * h) - rho * v * v / r).max() < 1e-7


def test_cell_averages():
    """The IC equals the advected test's own at quad 4, and quad 8 is converged to round-off at nx = 32."""
    n = 32
    avg = {q: np.asarray(initial_conditions(cfg_of(n, quad=q))) for q in (4, 8, 16)}
    assert np.abs(avg[4] - vortex_avg(n, (0.5 * L, 0.5 * L), (0.0, 0.0))).max() < 1e-14
    assert np.abs(avg[8] - avg[16]).max() < 1e-13


@pytest.mark.parametrize("dim", (2, 3))
def test_shards(dim):
    """A shard's slices cut the full IC; the slab has Nx/4 cells of dz = dx, uniform in z, and Nx/4 must be whole."""
    n = 32
    cfg = cfg_of(n, dim)
    U = np.asarray(initial_conditions(cfg))
    cut = dict(x_slice=(8, 24), y_slice=(0, 16), z_slice=(2, 6))
    part = np.asarray(initial_conditions(cfg, **cut))
    if dim == 2:
        assert np.array_equal(part, U[:, 8:24, 0:16])
        return
    assert (cfg.Nz, cfg.Lz) == (8, 2.5) and U.shape == (5, 32, 32, 8) and not U[3].any()
    assert np.array_equal(part, U[:, 8:24, 0:16, 2:6]) and np.array_equal(U[..., 0], U[..., -1])
    with pytest.raises(ValueError, match="multiple of 4"):
        resolve(replace(cfg, Nx=30))


# {limiter: bounds} ~1.3x measured; the orders 64 -> 128 of L1, L2, Linf measured -0.1 .. +0.3 (CPU, FP64, HLLC, CFL 0.8). They are
# what the scheme gives, not 2: MC and van Leer run near 2.7 here, far from their asymptotic rate; minmod is at 2.
BOUNDS = {
    "minmod": dict(
        N64={
            "rho": (0.00362, 0.00887, 0.0622),
            "v": (0.0105, 0.024, 0.114),
            "P": (0.00538, 0.0149, 0.0892),
        },
        N128={
            "rho": (0.000929, 0.00224, 0.0165),
            "v": (0.00264, 0.00634, 0.0356),
            "P": (0.00137, 0.00376, 0.0206),
        },
        order_lo={"rho": (1.86, 1.88, 1.81), "v": (1.89, 1.82, 1.58), "P": (1.87, 1.89, 2.01)},
        order_hi={"rho": (2.26, 2.28, 2.21), "v": (2.29, 2.22, 1.98), "P": (2.27, 2.29, 2.41)},
    ),
    # measured (L1, L2, Linf) 64: rho 0.002788 0.006825 0.04783; v 0.008058 0.01848 0.08792; P 0.004135 0.01149 0.06863
    # 128: rho 0.0007148 0.001726 0.01272; v 0.002027 0.004878 0.02739; P 0.001052 0.002894 0.01585
    # orders 64 -> 128: rho 1.964 1.984 1.911; v 1.991 1.921 1.683; P 1.975 1.990 2.114
    "mc": dict(
        N64={
            "rho": (0.000735, 0.002, 0.0172),
            "v": (0.0022, 0.00531, 0.0297),
            "P": (0.00114, 0.00329, 0.0217),
        },
        N128={
            "rho": (0.000113, 0.000305, 0.00296),
            "v": (0.000353, 0.000801, 0.00607),
            "P": (0.000163, 0.00046, 0.00342),
        },
        order_lo={"rho": (2.6, 2.61, 2.43), "v": (2.54, 2.63, 2.19), "P": (2.7, 2.74, 2.57)},
        order_hi={"rho": (3.0, 3.01, 2.83), "v": (2.94, 3.03, 2.59), "P": (3.1, 3.14, 2.97)},
    ),
    # measured (L1, L2, Linf) 64: rho 0.0005653 0.00154 0.0132; v 0.001696 0.004087 0.02288; P 0.0008753 0.002529 0.01672
    # 128: rho 8.678e-05 0.0002348 0.002279; v 0.0002719 0.0006158 0.004667; P 0.0001254 0.0003535 0.002632
    # orders 64 -> 128: rho 2.704 2.713 2.534; v 2.641 2.730 2.294; P 2.803 2.839 2.668
    "vanleer": dict(
        N64={
            "rho": (0.00116, 0.00291, 0.0217),
            "v": (0.00282, 0.00825, 0.0459),
            "P": (0.00175, 0.00499, 0.03),
        },
        N128={
            "rho": (0.000167, 0.000427, 0.00421),
            "v": (0.000446, 0.00139, 0.0103),
            "P": (0.000244, 0.000702, 0.00525),
        },
        order_lo={"rho": (2.69, 2.67, 2.26), "v": (2.56, 2.47, 2.06), "P": (2.74, 2.73, 2.41)},
        order_hi={"rho": (3.09, 3.07, 2.66), "v": (2.96, 2.87, 2.46), "P": (3.14, 3.13, 2.81)},
    ),
    # measured (L1, L2, Linf) 64: rho 0.00089 0.002242 0.01666; v 0.002168 0.006344 0.03533; P 0.001346 0.003842 0.02305
    # 128: rho 0.0001285 0.0003286 0.00324; v 0.0003432 0.001067 0.007905; P 0.0001874 0.0005397 0.004041
    # orders 64 -> 128: rho 2.792 2.770 2.362; v 2.660 2.571 2.160; P 2.844 2.832 2.512
}
NORMS = ("L1", "L2", "Linf")


def _bounds(limiter, b, lo, hi):
    """Every norm of rho, v, P at both resolutions, and their orders between them, against the table."""
    err = {n: errors(n, 2, LIMITERS[limiter])[0] for n in (lo, hi)}
    for var in ("rho", "v", "P"):
        for j, norm in enumerate(NORMS):
            for n in (lo, hi):
                check(f"yee {limiter} N={n} {norm} {var}", err[n][var][j], b[f"N{n}"][var][j])
            rate = float(np.log2(err[lo][var][j] / err[hi][var][j]))
            check(
                f"yee {limiter} {norm} {var} order {lo}->{hi}",
                rate,
                b["order_lo"][var][j],
                lower=True,
            )
            check(f"yee {limiter} {norm} {var} order {lo}->{hi}", rate, b["order_hi"][var][j])


@pytest.mark.parametrize("limiter", list(LIMITERS))
def test_order(limiter):
    """L1, L2, Linf of rho, v, P at 64^2 and 128^2 and the orders between them, per limiter."""
    _bounds(limiter, BOUNDS[limiter], 64, 128)


# One A100, Pallas kernel measured, the same bands; 2048^2 gives L1 rho orders 2.01, 2.10, 2.19 (minmod, MC, van Leer).
BOUNDS_GPU = {
    "minmod": dict(
        N256={
            "rho": (0.000229, 0.000562, 0.00463),
            "v": (0.000656, 0.00165, 0.011),
            "P": (0.000336, 0.000922, 0.00517),
        },
        N512={
            "rho": (5.62e-05, 0.00014, 0.00124),
            "v": (0.000163, 0.000421, 0.00326),
            "P": (8.29e-05, 0.000226, 0.00135),
        },
        order_lo={"rho": (1.92, 1.91, 1.79), "v": (1.91, 1.87, 1.65), "P": (1.92, 1.93, 1.84)},
        order_hi={"rho": (2.32, 2.31, 2.19), "v": (2.31, 2.27, 2.05), "P": (2.32, 2.33, 2.24)},
    ),
    # measured orders 256 -> 512: rho 2.024 2.007 1.894; v 2.009 1.966 1.752; P 2.021 2.025 1.940
    "mc": dict(
        N256={
            "rho": (1.95e-05, 4.65e-05, 0.00046),
            "v": (6.27e-05, 0.000133, 0.00159),
            "P": (2.73e-05, 6.75e-05, 0.000504),
        },
        N512={
            "rho": (3.43e-06, 6.41e-06, 6.14e-05),
            "v": (1.21e-05, 1.89e-05, 0.000355),
            "P": (4.9e-06, 9.41e-06, 7.34e-05),
        },
        order_lo={"rho": (2.41, 2.76, 2.81), "v": (2.27, 2.71, 2.07), "P": (2.38, 2.74, 2.68)},
        order_hi={"rho": (2.81, 3.16, 3.21), "v": (2.67, 3.11, 2.47), "P": (2.78, 3.14, 3.08)},
    ),
    # measured orders 256 -> 512: rho 2.509 2.857 2.906; v 2.371 2.812 2.166; P 2.479 2.843 2.778
    "vanleer": dict(
        N256={
            "rho": (2.6e-05, 6.36e-05, 0.000731),
            "v": (8.49e-05, 0.000261, 0.00252),
            "P": (3.68e-05, 9.98e-05, 0.000874),
        },
        N512={
            "rho": (4.27e-06, 9.05e-06, 0.000115),
            "v": (1.61e-05, 4.04e-05, 0.000576),
            "P": (6.09e-06, 1.39e-05, 0.000135),
        },
        order_lo={"rho": (2.5, 2.71, 2.57), "v": (2.3, 2.59, 2.03), "P": (2.49, 2.74, 2.59)},
        order_hi={"rho": (2.9, 3.11, 2.97), "v": (2.7, 2.99, 2.43), "P": (2.89, 3.14, 2.99)},
    ),
    # measured orders 256 -> 512: rho 2.605 2.812 2.667; v 2.400 2.695 2.131; P 2.595 2.840 2.695
}


@gpu_only
@pytest.mark.parametrize("limiter", list(LIMITERS))
def test_order_gpu(limiter):
    """The same at 256^2 and 512^2 on a GPU."""
    _bounds(limiter, BOUNDS_GPU[limiter], 256, 512)


def test_extruded():
    """The 3D slab at 32 stays uniform in z to round-off and gives the 2D L1 (dt differs): 0.91 % apart at most, measured."""
    e3, U = errors(32, 3, 1)
    e2, _ = errors(32, 2, 1)
    check("yee slab z spread", float(np.abs(U - U.mean(axis=-1, keepdims=True)).max()), 1e-13)
    for var in e2:
        check(f"yee slab / 2D L1 {var}", abs(e3[var][0] / e2[var][0] - 1.0), 0.012)
