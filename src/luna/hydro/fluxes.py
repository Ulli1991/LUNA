"""HLLC and HLL Riemann solvers: primitive face states in, conservative flux out."""

from functools import partial

import jax
import jax.numpy as jnp


def rotate_primitive_pair(W_L, W_R, axis):
    """Rotate L/R primitive states into the (normal, transverse) frame of ``_hllc_core``.

    Returns (rho_L, rho_R, vn_L, vn_R, P_L, P_R, vt1_L, vt1_R, vt2_L, vt2_R); missing
    transverse velocities in 1D/2D are zero.
    """
    ndim = W_L.shape[0] - 2
    rho_L, rho_R = W_L[0], W_R[0]
    P_L, P_R = W_L[ndim + 1], W_R[ndim + 1]
    z = jnp.zeros_like(rho_L)
    order = [axis] + [k for k in range(ndim) if k != axis]
    v_L = [W_L[1 + k] for k in order] + [z] * (3 - ndim)
    v_R = [W_R[1 + k] for k in order] + [z] * (3 - ndim)
    return (rho_L, rho_R, v_L[0], v_R[0], P_L, P_R, v_L[1], v_R[1], v_L[2], v_R[2])


def unrotate_flux(F_rho, F_mn, F_mt1, F_mt2, F_E, *, axis, ndim):
    """Stack normal-frame flux components back into (rho, momenta..., E) order."""
    if ndim == 1:
        return jnp.stack([F_rho, F_mn, F_E])
    F_t = (F_mt1, F_mt2)
    mom = []
    t = 0
    for k in range(ndim):
        if k == axis:
            mom.append(F_mn)
        else:
            mom.append(F_t[t])
            t += 1
    return jnp.stack([F_rho, *mom, F_E])


def solve_in_normal_frame(core, W_L, W_R, axis, gamma):
    """Rotate face states into the normal frame, run ``core``, rotate the flux back."""
    ndim = W_L.shape[0] - 2
    if ndim == 1:
        axis = 0
    F = core(*rotate_primitive_pair(W_L, W_R, axis), gamma)
    return unrotate_flux(*F, axis=axis, ndim=ndim)


def _nz(d):
    """``d`` off exact zero, so the VJP of an unselected branch cannot NaN; no epsilon, so no unit system is special.

    The old absolute 1e-20 changed fluxes wherever rho c < 1e-20 in run units (cgs gas). A threshold relative to
    the terms of ``d`` (a difference or a product of one) below round-off fires only at ``d == 0``, and a computed
    one changed XLA's FMA contraction of the default step (1.6e-15), so the guard is the exact zero itself. There
    the quotient never reaches the flux (numerator 0, or its branch unselected), and 1, not ``finfo.tiny``, keeps
    ``(P_R - P_L) / d`` finite at c^2 < 0. Gradients still overflow where ``d^2`` underflows (|d| < 1e-154).
    """
    return jnp.where(d == 0, 1.0, d)


def _hllc_core(rho_L, rho_R, vn_L, vn_R, P_L, P_R, vt1_L, vt1_R, vt2_L, vt2_R, gamma):
    """HLLC flux (F_rho, F_mn, F_mt1, F_mt2, F_E) in the normal frame (Toro 2009, ch. 10)."""
    # Reciprocals reused: 7 divisions per face instead of 11.
    inv_gm1 = 1.0 / (gamma - 1.0)
    inv_rho_L = 1.0 / rho_L
    inv_rho_R = 1.0 / rho_R
    # A face state with c^2 < 0 (negative rho or P) made c NaN: every branch test failed, F_R was taken, and
    # the NaN sqrt partial poisoned the VJP. Same selection, safe sqrt.
    c2_L = gamma * P_L * inv_rho_L
    c2_R = gamma * P_R * inv_rho_R
    ok = (c2_L >= 0) & (c2_R >= 0)
    c_L = jnp.where(c2_L > 0, jnp.sqrt(jnp.where(c2_L > 0, c2_L, 1.0)), 0.0)
    c_R = jnp.where(c2_R > 0, jnp.sqrt(jnp.where(c2_R > 0, c2_R, 1.0)), 0.0)
    S_L = jnp.minimum(vn_L - c_L, vn_R - c_R)
    S_R = jnp.maximum(vn_L + c_L, vn_R + c_R)
    denom_L = rho_L * (S_L - vn_L)
    denom_R = rho_R * (S_R - vn_R)

    # Divisions are kept off exact zero so the VJP of unselected branches cannot NaN (_nz, no unitful epsilon).
    S_M = (P_R - P_L + denom_L * vn_L - denom_R * vn_R) / _nz(denom_L - denom_R)
    rho_star_L = denom_L / _nz(S_L - S_M)
    rho_star_R = denom_R / _nz(S_R - S_M)

    ke_L = 0.5 * (vn_L * vn_L + vt1_L * vt1_L + vt2_L * vt2_L)
    ke_R = 0.5 * (vn_R * vn_R + vt1_R * vt1_R + vt2_R * vt2_R)
    E_L = P_L * inv_gm1 + rho_L * ke_L
    E_R = P_R * inv_gm1 + rho_R * ke_R
    E_star_L = E_L * inv_rho_L + (S_M - vn_L) * (S_M + P_L * (1.0 / _nz(denom_L)))
    E_star_R = E_R * inv_rho_R + (S_M - vn_R) * (S_M + P_R * (1.0 / _nz(denom_R)))

    rho_vn_L = rho_L * vn_L
    rho_vn_R = rho_R * vn_R

    def comp(F_L_i, F_R_i, U_L_i, U_R_i, U_star_L_i, U_star_R_i):
        f_starL = F_L_i + S_L * (U_star_L_i - U_L_i)
        f_starR = F_R_i + S_R * (U_star_R_i - U_R_i)
        return jnp.where(
            ok & (S_L >= 0),
            F_L_i,
            jnp.where(ok & (S_M >= 0), f_starL, jnp.where(ok & (S_R > 0), f_starR, F_R_i)),
        )

    F_rho = comp(rho_vn_L, rho_vn_R, rho_L, rho_R, rho_star_L, rho_star_R)
    F_mn = comp(
        rho_vn_L * vn_L + P_L,
        rho_vn_R * vn_R + P_R,
        rho_L * vn_L,
        rho_R * vn_R,
        rho_star_L * S_M,
        rho_star_R * S_M,
    )
    F_mt1 = comp(
        rho_vn_L * vt1_L,
        rho_vn_R * vt1_R,
        rho_L * vt1_L,
        rho_R * vt1_R,
        rho_star_L * vt1_L,
        rho_star_R * vt1_R,
    )
    F_mt2 = comp(
        rho_vn_L * vt2_L,
        rho_vn_R * vt2_R,
        rho_L * vt2_L,
        rho_R * vt2_R,
        rho_star_L * vt2_L,
        rho_star_R * vt2_R,
    )
    F_E = comp(
        (E_L + P_L) * vn_L,
        (E_R + P_R) * vn_R,
        E_L,
        E_R,
        rho_star_L * E_star_L,
        rho_star_R * E_star_R,
    )
    return F_rho, F_mn, F_mt1, F_mt2, F_E


def _hllc_core_fast(rho_L, rho_R, vn_L, vn_R, P_L, P_R, vt1_L, vt1_R, vt2_L, vt2_R, gamma):
    """Single-side 4-division HLLC core for the fused Pallas kernel, algebraically equal to ``_hllc_core``.

    Float64 difference from ``_hllc_core``: at most 4e-16 of the face's flux scale (rho, P and the wave speeds),
    but up to 3e-12 of the face's largest flux component where the fluxes nearly cancel (log-normal states).

    Selects the upwind side once via ``left``, computes energy and star state on that side only,
    and uses ``F*_rho = S_M rho*``, ``F*_mn = S_M F*_rho + p*``, ``F*_E = S_M (S (E + p*) - (E + P) vn) / (S - S_M)``,
    and ``F_mt = F_rho vt`` across all four wave regimes (4 FP64 divisions instead of 7).
    """
    if rho_L.dtype == jnp.float32:
        return _hllc_core(rho_L, rho_R, vn_L, vn_R, P_L, P_R, vt1_L, vt1_R, vt2_L, vt2_R, gamma)
    inv_gm1 = 1.0 / (gamma - 1.0)
    c2_L = gamma * P_L / rho_L
    c2_R = gamma * P_R / rho_R
    ok = (c2_L >= 0.0) & (c2_R >= 0.0)
    c_L = jnp.where(c2_L > 0.0, jnp.sqrt(jnp.where(c2_L > 0.0, c2_L, 1.0)), 0.0)
    c_R = jnp.where(c2_R > 0.0, jnp.sqrt(jnp.where(c2_R > 0.0, c2_R, 1.0)), 0.0)
    S_L = jnp.minimum(vn_L - c_L, vn_R - c_R)
    S_R = jnp.maximum(vn_L + c_L, vn_R + c_R)
    denom_L = rho_L * (S_L - vn_L)
    denom_R = rho_R * (S_R - vn_R)

    S_M = (P_R - P_L + denom_L * vn_L - denom_R * vn_R) / _nz(denom_L - denom_R)
    left = ok & ((S_L >= 0.0) | (S_M >= 0.0))
    supersonic = (~ok) | jnp.where(left, S_L >= 0.0, S_R <= 0.0)

    rho = jnp.where(left, rho_L, rho_R)
    vn = jnp.where(left, vn_L, vn_R)
    P = jnp.where(left, P_L, P_R)
    vt1 = jnp.where(left, vt1_L, vt1_R)
    vt2 = jnp.where(left, vt2_L, vt2_R)
    S = jnp.where(left, S_L, S_R)
    denom = jnp.where(left, denom_L, denom_R)

    E = P * inv_gm1 + 0.5 * rho * (vn * vn + vt1 * vt1 + vt2 * vt2)
    inv_dS = 1.0 / _nz(S - S_M)
    p_star = P + denom * (S_M - vn)
    rho_star = denom * inv_dS
    F_E_side = (E + P) * vn
    H_star = (S * (E + p_star) - F_E_side) * inv_dS

    F_rho = jnp.where(supersonic, rho * vn, S_M * rho_star)
    F_mn = jnp.where(supersonic, rho * vn * vn + P, S_M * F_rho + p_star)
    F_mt1 = F_rho * vt1
    F_mt2 = F_rho * vt2
    F_E = jnp.where(supersonic, F_E_side, S_M * H_star)
    return F_rho, F_mn, F_mt1, F_mt2, F_E


def hllc_flux_primitive_1d(W_L, W_R, axis, gamma):
    """HLLC flux for 1D Euler, W = [rho, vx, P]."""
    return solve_in_normal_frame(_hllc_core, W_L, W_R, axis, gamma)


def hllc_flux_primitive_2d(W_L, W_R, axis, gamma):
    """HLLC flux for 2D Euler, W = [rho, vx, vy, P]."""
    return solve_in_normal_frame(_hllc_core, W_L, W_R, axis, gamma)


def hllc_flux_primitive_3d(W_L, W_R, axis, gamma):
    """HLLC flux for 3D Euler, W = [rho, vx, vy, vz, P]."""
    return solve_in_normal_frame(_hllc_core, W_L, W_R, axis, gamma)


@partial(jax.jit, static_argnums=(2, 3))
def hllc_flux_primitive(W_L, W_R, axis, gamma):
    """HLLC conservative flux from primitive face states (1D/2D/3D by variable count)."""
    Nvar = W_L.shape[0]
    if Nvar not in (3, 4, 5):
        raise ValueError(
            f"hllc_flux_primitive only supports 1D (3), 2D (4), or 3D (5) vars, got {Nvar}"
        )
    return solve_in_normal_frame(_hllc_core, W_L, W_R, axis, gamma)


def _hll_core(rho_L, rho_R, vn_L, vn_R, P_L, P_R, vt1_L, vt1_R, vt2_L, vt2_R, gamma):
    """Two-wave HLL flux (F_rho, F_mn, F_mt1, F_mt2, F_E) in the normal frame; no contact wave."""
    # Reciprocals reused: 3 divisions per face instead of 5.
    inv_gm1 = 1.0 / (gamma - 1.0)
    inv_rho_L = 1.0 / rho_L
    inv_rho_R = 1.0 / rho_R
    c2_L = gamma * P_L * inv_rho_L  # c^2 < 0: c = 0 by a safe sqrt (finite VJP)
    c2_R = gamma * P_R * inv_rho_R
    c_L = jnp.where(c2_L > 0, jnp.sqrt(jnp.where(c2_L > 0, c2_L, 1.0)), 0.0)
    c_R = jnp.where(c2_R > 0, jnp.sqrt(jnp.where(c2_R > 0, c2_R, 1.0)), 0.0)
    S_L = jnp.minimum(vn_L - c_L, vn_R - c_R)
    S_R = jnp.maximum(vn_L + c_L, vn_R + c_R)

    ke_L = 0.5 * (vn_L * vn_L + vt1_L * vt1_L + vt2_L * vt2_L)
    ke_R = 0.5 * (vn_R * vn_R + vt1_R * vt1_R + vt2_R * vt2_R)
    E_L = P_L * inv_gm1 + rho_L * ke_L
    E_R = P_R * inv_gm1 + rho_R * ke_R

    inv_dS = 1.0 / (S_R - S_L)

    def comp(F_L_i, F_R_i, U_L_i, U_R_i):
        f_mid = (S_R * F_L_i - S_L * F_R_i + S_L * S_R * (U_R_i - U_L_i)) * inv_dS
        return jnp.where(S_L >= 0.0, F_L_i, jnp.where(S_R <= 0.0, F_R_i, f_mid))

    rho_vn_L = rho_L * vn_L
    rho_vn_R = rho_R * vn_R
    F_rho = comp(rho_vn_L, rho_vn_R, rho_L, rho_R)
    F_mn = comp(rho_vn_L * vn_L + P_L, rho_vn_R * vn_R + P_R, rho_L * vn_L, rho_R * vn_R)
    F_mt1 = comp(rho_vn_L * vt1_L, rho_vn_R * vt1_R, rho_L * vt1_L, rho_R * vt1_R)
    F_mt2 = comp(rho_vn_L * vt2_L, rho_vn_R * vt2_R, rho_L * vt2_L, rho_R * vt2_R)
    F_E = comp((E_L + P_L) * vn_L, (E_R + P_R) * vn_R, E_L, E_R)
    return F_rho, F_mn, F_mt1, F_mt2, F_E


@partial(jax.jit, static_argnums=(2, 3))
def hll_flux_primitive(W_L, W_R, axis, gamma):
    """HLL conservative flux from primitive face states (1D/2D/3D by variable count)."""
    Nvar = W_L.shape[0]
    if Nvar not in (3, 4, 5):
        raise ValueError(
            f"hll_flux_primitive only supports 1D (3), 2D (4), or 3D (5) vars, got {Nvar}"
        )
    return solve_in_normal_frame(_hll_core, W_L, W_R, axis, gamma)
