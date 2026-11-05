"""Isentropic vortex (Yee, Sandham & Djomehri 1999, JCP 150, 199, eqs. 3.1-3.2), 2D and extruded 3D: a steady state, as cell averages."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ._grid import local_range


@dataclass(frozen=True)
class Params:
    """Yee-Vortex-2D's and Yee-Vortex-3D's parameters, cfg.problem."""
    beta: float = 5.0
    vx: float = 0.0                       # uniform flow carrying the vortex
    vy: float = 0.0
    quad: int = 8                         # Gauss-Legendre points per axis of a cell; 1 samples the centre


def transverse(cfg):
    """Nz/Lz of the extruded slab: Nx/4 cells, dz = dx."""
    if cfg.Nx % 4:
        raise ValueError(f"Yee-Vortex-3D has Nz = Nx/4; Nx={cfg.Nx} is not a multiple of 4")
    return dict(Nz=cfg.Nx // 4, Lz=cfg.Lx / 4)


def primitives(dx, dy, gamma, beta, vx=0.0, vy=0.0):
    """rho, vx, vy, p at (dx, dy) from the vortex centre: one vortex, its periodic images are not summed."""
    f = jnp.exp(1.0 - dx * dx - dy * dy)
    T = 1.0 - (gamma - 1.0) * beta * beta / (8.0 * gamma * jnp.pi * jnp.pi) * f
    rho = T ** (1.0 / (gamma - 1.0))
    w = beta / (2.0 * jnp.pi) * jnp.sqrt(f)
    return rho, vx - w * dy, vy + w * dx, rho * T


def cell_averages(cfg, t=0.0, x_slice=None, y_slice=None):
    """(rho, mx, my, E) averaged over each (Nx, Ny) cell, the vortex at the box centre + (vx, vy) t, wrapped."""
    par, gamma = cfg.problem, cfg.gamma
    Lx, Ly = cfg.Lx, cfg.Ly
    hx, hy = Lx / cfg.Nx, Ly / cfg.Ny
    cx, cy = 0.5 * Lx + par.vx * t, 0.5 * Ly + par.vy * t
    nodes, weights = np.polynomial.legendre.leggauss(par.quad)
    ix = jnp.arange(*local_range(cfg.Nx, x_slice))[:, None]
    iy = jnp.arange(*local_range(cfg.Ny, y_slice))[None, :]
    U = 0.0
    for gx, wx in zip(nodes, weights):
        for gy, wy in zip(nodes, weights):
            dx = ((ix + 0.5 + 0.5 * gx) * hx - cx + 0.5 * Lx) % Lx - 0.5 * Lx
            dy = ((iy + 0.5 + 0.5 * gy) * hy - cy + 0.5 * Ly) % Ly - 0.5 * Ly
            rho, u, v, p = primitives(dx, dy, gamma, par.beta, par.vx, par.vy)
            E = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
            U = U + 0.25 * wx * wy * jnp.stack([rho, rho * u, rho * v, E], axis=0)
    return U


def yee_vortex(cfg, x_slice=None, y_slice=None, z_slice=None):
    """U of the 2D vortex at the box centre."""
    return cell_averages(cfg, 0.0, x_slice, y_slice)


def yee_vortex_3d(cfg, x_slice=None, y_slice=None, z_slice=None):
    """U of the vortex extruded along z on the slab `transverse` chose."""
    rho, mx, my, E = cell_averages(cfg, 0.0, x_slice, y_slice)
    start, end = local_range(cfg.Nz, z_slice)
    U = jnp.stack([rho, mx, my, jnp.zeros_like(rho), E], axis=0)[..., None]
    return jnp.broadcast_to(U, U.shape[:3] + (end - start,))
