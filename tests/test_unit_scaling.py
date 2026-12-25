"""Results do not depend on the unit system: kernels under rho -> a rho, v -> b v (powers of two), bit for bit.

Every absolute epsilon on a unitful quantity breaks this where the quantity is small in the run's units (cgs
gas: rho ~ 1e-24, rho c ~ 1e-18); research_notes/LUNA/unit_scaling_audit_2026-12-21.md. The scale factors are
the powers of two nearest Arepo units (kpc, 1e10 Msun, km/s) -> cgs, so covariance is exact, not round-off.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from luna.hydro import fluxes

GAMMA = 5.0 / 3.0
A_CGS, B_CGS = 2.0**-70, 2.0**17  # density and velocity, Arepo -> cgs


def _logu(rng, lo, hi, n):
    return 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), n)


def _faces(regime, n=4000, seed=20261221):
    """Primitive face pairs (rho_L, rho_R, vn_L, vn_R, P_L, P_R, vt1_L, vt1_R, vt2_L, vt2_R)."""
    rng = np.random.default_rng(seed)
    if regime == "near_vacuum":
        r = (_logu(rng, 1e-14, 1e-6, n), _logu(rng, 1e-3, 1e1, n))
        P = (_logu(rng, 1e-18, 1e-8, n), _logu(rng, 1e-3, 1e1, n))
    elif regime == "both_vacuum":
        r = (_logu(rng, 1e-14, 1e-8, n), _logu(rng, 1e-14, 1e-8, n))
        P = (_logu(rng, 1e-20, 1e-12, n), _logu(rng, 1e-20, 1e-12, n))
    elif regime == "cold":
        r = (_logu(rng, 1e-2, 1e2, n), _logu(rng, 1e-2, 1e2, n))
        P = (r[0] * _logu(rng, 1e-16, 1e-10, n), r[1] * _logu(rng, 1e-16, 1e-10, n))
    elif regime == "generic":
        r = (_logu(rng, 1e-3, 1e3, n), _logu(rng, 1e-3, 1e3, n))
        P = (_logu(rng, 1e-3, 1e3, n), _logu(rng, 1e-3, 1e3, n))
    else:
        raise ValueError(regime)
    v = [rng.normal(0.0, 1.0, n) for _ in range(6)]
    return r[0], r[1], v[0], v[1], P[0], P[1], v[2], v[3], v[4], v[5]


def _scale_faces(s, a, b):
    rL, rR, vL, vR, PL, PR, t1L, t1R, t2L, t2R = s
    p = a * b * b
    return a * rL, a * rR, b * vL, b * vR, p * PL, p * PR, b * t1L, b * t1R, b * t2L, b * t2R


@pytest.mark.parametrize("core", ["_hllc_core", "_hllc_core_fast"])
@pytest.mark.parametrize("regime", ["near_vacuum", "both_vacuum", "cold", "generic"])
@pytest.mark.parametrize("a, b", [(A_CGS, B_CGS), (1.0 / A_CGS, 1.0 / B_CGS)])
def test_hllc_flux_is_unit_covariant(core, regime, a, b):
    """F(a rho, b v, a b^2 P) == (a b, a b^2, a b^2, a b^2, a b^3) F, bit for bit (was 0.46 off near vacuum)."""
    f = jax.jit(getattr(fluxes, core), static_argnums=(10,))
    s = _faces(regime)
    ref = f(*map(jnp.asarray, s), GAMMA)
    out = f(*map(jnp.asarray, _scale_faces(s, a, b)), GAMMA)
    for i, k in enumerate((a * b, a * b * b, a * b * b, a * b * b, a * b**3)):
        back = np.asarray(out[i]) / k
        bad = back != np.asarray(ref[i])
        assert not bad.any(), (core, regime, i, int(bad.sum()))


EDGE_FACES = {
    "exact contact": (1.0, 0.1, 0.5, 0.5, 1.0, 1.0),
    "cold at rest": (1.0, 0.5, 0.0, 0.0, 0.0, 0.0),
    "cold colliding": (1.0, 0.5, 1.0, -1.0, 0.0, 0.0),
    "negative P at rest": (1.0, 1.0, 0.0, 0.0, -1.0, 0.0),
    "near vacuum": (1e-30, 1.0, 0.0, 0.0, 1e-40, 1.0),
    "both near vacuum": (1e-30, 1e-30, 0.1, -0.1, 1e-45, 1e-45),
    "cgs IGM": (2.3e-31, 2.0e-31, 1e6, -1e6, 3e-19, 2.9e-19),
}


@pytest.mark.parametrize("core", ["_hllc_core", "_hllc_core_fast"])
@pytest.mark.parametrize("face", list(EDGE_FACES))
def test_hllc_vjp_finite_at_edge_faces(core, face):
    """The guard's purpose: no NaN in the VJP of unselected branches (contact, cold, c^2 < 0, vacuum)."""
    fn = getattr(fluxes, core)
    x = jnp.asarray(EDGE_FACES[face] + (0.3, -0.2, 0.1, 0.0), dtype=jnp.float64)
    g = jax.grad(lambda x: sum(jnp.sum(o) for o in fn(*[x[i] for i in range(10)], GAMMA)))(x)
    assert np.all(np.isfinite(np.asarray(g))), (core, face, g)


def _hot_halo_1d(n=256, seed=7):
    """A hot halo in Arepo units (n_H 1e-6..1e-3, c 30..300 km/s): rho 1e-8..1e-5, as (rho, v, P)."""
    rng = np.random.default_rng(seed)
    rho = 10.0 ** rng.uniform(-8, -5, n)
    return np.stack([rho, 100.0 * rng.normal(0.0, 1.0, n), rho * 10.0 ** rng.uniform(3, 5, n)])


def test_muscl_hancock_hot_halo_arepo_vs_cgs_bitwise():
    """20 HLLC steps of a hot halo in Arepo units and in the powers of two of cgs agree bit for bit."""
    from luna.hydro.conversions import prim_to_cons
    from luna.time_integration import integrators

    a, b, c = A_CGS, B_CGS, 2.0**71
    W = _hot_halo_1d()
    out, dt_ref = [], None
    for sa, sb, sc in ((1.0, 1.0, 1.0), (a, b, c)):
        dx = sc / W.shape[1]
        cdt, step = integrators.create_muscl_hancock_modular_step(
            None,
            GAMMA,
            2,
            0,
            dx,
            dx,
            dx,
            1.0 / dx,
            1.0 / dx,
            1.0 / dx,
            0,
            1,
            0.4,
            riemann_solver="hllc",
            allow_first_order=True,
        )
        U = prim_to_cons(jnp.asarray(W * np.array([sa, sb, sa * sb * sb])[:, None]), GAMMA)
        dt_ref = float(cdt(U)) if dt_ref is None else dt_ref
        dt = (sc / sb) * dt_ref  # the same physical dt in both unit systems
        for _ in range(20):
            U = step(U, dt)
        out.append(np.asarray(U) / np.array([sa, sa * sb, sa * sb * sb])[:, None])
    assert np.all(np.isfinite(out[0]))
    assert np.array_equal(out[0], out[1]), np.max(
        np.abs(out[0] - out[1]) / (np.abs(out[0]) + 1e-300)
    )


def _cloud(n=16, seed=3):
    """A lumpy off-centre cloud, O(1) density (positive)."""
    rng = np.random.default_rng(seed)
    x = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r2 = (X - 0.6) ** 2 + (Y - 0.45) ** 2 + 2.0 * (Z - 0.4) ** 2
    return np.exp(-r2 / 0.02) * (1.0 + 0.1 * rng.random((n, n, n)))


@pytest.mark.parametrize("a", [2.0**-100, 2.0**-70, 2.0**70])
@pytest.mark.parametrize("c", [1.0, 2.0**10])
def test_multipole_faces_are_unit_covariant(a, c):
    """faces(a rho, c dx) == a c^2 faces(rho, dx) bit for bit (was off by 0.16 to 800 with `+ 1e-30`)."""
    from luna.gravity.poisson_bc import multipole_dirichlet_face_values as faces

    rho, dx = _cloud(), 1.0 / 16
    ref = np.asarray(faces(jnp.asarray(rho), dx, 1.0))
    out = np.asarray(faces(jnp.asarray(a * rho), c * dx, 1.0)) / (a * c * c)
    assert np.array_equal(out, ref), np.max(np.abs(out - ref)) / np.max(np.abs(ref))
    assert np.all(np.asarray(faces(jnp.zeros_like(jnp.asarray(rho)), dx, 1.0)) == 0.0)


def test_sharded_multipole_faces_are_unit_covariant():
    """The shard_map face values (gravity/isolated.py) scale with the source bit for bit, also on 2 x 1 x 1."""
    from jax.sharding import Mesh, PartitionSpec as P

    from luna.gravity.isolated import _face_phi

    try:
        from jax import shard_map
    except ImportError:  # older jax
        from jax.experimental.shard_map import shard_map
    n_dev = 2 if len(jax.devices()) >= 2 else 1
    mesh = Mesh(np.array(jax.devices()[:n_dev]).reshape(n_dev, 1, 1), ("x", "y", "z"))
    rho, dx = _cloud(), 1.0 / 16
    keys = [(ax, side) for ax in range(3) for side in range(2)]

    def body(r_l):
        f = _face_phi(r_l, dx, 1.0, mesh, rho.shape)
        return tuple(f[k][None] for k in keys)

    specs = (P("x"), P("x"), P(None, "x"), P(None, "x"), P(None, "x"), P(None, "x"))
    faces = jax.jit(
        shard_map(body, mesh=mesh, in_specs=P("x", "y", "z"), out_specs=specs, check_vma=False)
    )
    ref = [np.asarray(x) for x in faces(jnp.asarray(rho))]
    for a in (2.0**-100, 2.0**70):
        out = [np.asarray(x) for x in faces(jnp.asarray(a * rho))]
        for k, r_, o in zip(keys, ref, out):
            assert np.array_equal(o / a, r_), (
                a,
                k,
                np.max(np.abs(o / a - r_)) / np.max(np.abs(r_)),
            )


def _radiation_field(shape, kind):
    """(E, F...) on a periodic grid, |F| <= c_hat E with c_hat = 3."""
    x = np.meshgrid(*[(np.arange(n) + 0.5) / n for n in shape], indexing="ij")
    if kind == "O(1)":
        E = 1.0 + 0.5 * np.sin(2 * np.pi * x[0])
    elif kind == "front":
        E = np.where(x[0] < 0.5, 1.0, 1e-25)
    elif kind == "dark":
        E = 1e-32 * (1.0 + 0.5 * np.sin(2 * np.pi * x[0]))
    else:
        raise ValueError(kind)
    F = [0.5 * 3.0 * E * np.cos(2 * np.pi * x[-1] + k) for k in range(len(shape))]
    F[0] = np.where(x[0] > 0.75, 0.0, F[0])  # some cells with F = 0
    return np.stack([E, *F])


@pytest.mark.parametrize("scheme", ["rk2", "hancock_split"])
@pytest.mark.parametrize("kind", ["O(1)", "front", "dark"])
@pytest.mark.parametrize("e, b", [(2.0**-37, 2.0**17), (2.0**40, 2.0**-10), (2.0**-100, 1.0)])
def test_m1_step_is_unit_covariant(scheme, kind, e, b):
    """m1_step(e E, e b F; b c_hat, c dx, c/b dt) == scaled m1_step(E, F), bit for bit (dark field was 0.5 off)."""
    from luna.radiation import m1

    shape, chat, c = (32, 32), 3.0, 2.0**5
    R0 = _radiation_field(shape, kind)
    dt, dx = 0.2 / shape[0] / chat, 1.0 / shape[0]
    s = np.array([e, e * b, e * b])[:, None, None]
    ref = np.asarray(m1.m1_step(jnp.asarray(R0), dt, dx, chat=chat, scheme=scheme))
    out = (
        np.asarray(
            m1.m1_step(jnp.asarray(R0 * s), dt * c / b, dx * c, chat=chat * b, scheme=scheme)
        )
        / s
    )
    assert np.all(np.isfinite(ref))
    assert np.array_equal(out, ref), np.max(np.abs(out - ref) / (np.abs(ref) + 1e-300))


def test_m1_closure_and_force_split_are_unit_covariant():
    """_closure (f, 1/|F|), m1_floor and the force split of apply_force under E -> e E, F -> e b F."""
    from luna.radiation import coupling, m1

    rng = np.random.default_rng(5)
    E = np.concatenate([10.0 ** rng.uniform(-45, 5, 2000), [0.0, 0.0, 1e-40]])
    F = 3.0 * E[None] * rng.uniform(-0.7, 0.7, (2, E.size))
    F[:, -3] = 0.0
    F[:, -1] = 0.0
    for e, b in ((2.0**-60, 2.0**17), (2.0**40, 1.0)):
        s, inv = m1._closure(jnp.asarray(E), [jnp.asarray(f) for f in F], 3.0)
        s2, inv2 = m1._closure(jnp.asarray(e * E), [jnp.asarray(e * b * f) for f in F], 3.0 * b)
        assert np.array_equal(np.asarray(s2), np.asarray(s))
        assert np.array_equal(np.asarray(inv2) * (e * b), np.asarray(inv))
        R = np.concatenate([E[None], 1.3 * F])  # some cells over the flux limit
        fl = np.asarray(m1.m1_floor(jnp.asarray(R), 3.0))
        sc = np.array([e, e * b, e * b])[:, None]
        assert np.array_equal(np.asarray(m1.m1_floor(jnp.asarray(R * sc), 3.0 * b)) / sc, fl)
    # reverse mode at F = 0: the floor is the identity inside the flux limit, in any unit system
    floor_F = jax.grad(lambda F, E, chat: m1.m1_floor(jnp.stack([E, F, 0.0 * F]), chat)[1])
    for E0 in (10.0, 1e-10, 1e-30):
        for chat in (3.0, 3.0 * 2.0**17):
            assert floor_F(0.0, E0, chat) == 1.0, (E0, chat)
    # apply_force: the share of the work each group takes is dimensionless (dF tiny, as in a dark region)
    U = np.stack([np.ones(8), np.zeros(8), np.zeros(8), np.ones(8)])  # 2-D: rho, mx, my, E
    R = np.zeros((2, 3, 8))
    dF = 1e-32 * rng.uniform(0.0, 1.0, (2, 2, 8))
    dF[:, :, 0] = 0.0
    a = 2.0**-40
    U1, R1 = coupling.apply_force(jnp.asarray(U), jnp.asarray(R), jnp.asarray(dF), chat=1.0)
    U2, R2 = coupling.apply_force(
        jnp.asarray(U * a), jnp.asarray(R * a), jnp.asarray(dF * a), chat=1.0
    )
    assert np.array_equal(np.asarray(R2) / a, np.asarray(R1)) and np.any(np.asarray(R1) != 0)


@pytest.mark.parametrize("crit", ["lohner", "pressure_gradient"])
def test_amr_flags_are_scale_invariant(crit):
    """The flagged blocks do not change under u -> 2^k u (Löhner flagged none below |u| ~ 1e-14 with `+ 1e-30`)."""
    from luna.amr import driver
    from luna.amr.config import AMRConfig

    cfg = AMRConfig(ndim=1, box=(1.0,), base_grid=(256,), block_shape=(8,), n_ghost=2)
    nb = 32
    nbrs = jnp.asarray([[(i + 1) % nb, (i - 1) % nb] for i in range(nb)])
    x = (np.arange(256) + 0.5) / 256
    u = (1.0 + 0.3 * np.sin(2 * np.pi * x) + 0.2 * np.sin(14 * np.pi * x) ** 3).reshape(nb, 1, 8)
    u[20:] = 1.0  # a flat part that must stay unflagged
    data = np.concatenate([u, 0 * u, u / 0.4], axis=1)  # rho, m = 0, E: e_int = u / 0.4

    def flags(d):
        if crit == "lohner":
            return np.asarray(driver.flag_lohner(jnp.asarray(d), nbrs, nb, cfg, 0.05))
        return np.asarray(driver.flag_pressure_gradient(jnp.asarray(d), nbrs, nb, cfg, 0.02))

    ref = flags(data)
    assert 0 < ref.sum() < nb
    for k in (-50, -70, -100, 40):  # rho -> a rho, e_int -> a e_int
        a = 2.0**k
        assert np.array_equal(flags(data * np.array([a, a, a * a])[None, :, None]), ref), (crit, k)
    assert not flags(0.0 * data).any()


def _arepo_pow2(k_len, k_mass, k_vel):
    """Arepo units with the base units times powers of two (exact factors between the two systems)."""
    from luna.units import UnitSystem, arepo_unit_system

    A = arepo_unit_system()
    return UnitSystem(
        UnitLength_in_cm=A.UnitLength_in_cm * 2.0**k_len,
        UnitMass_in_g=A.UnitMass_in_g * 2.0**k_mass,
        UnitVelocity_in_cm_per_s=A.UnitVelocity_in_cm_per_s * 2.0**k_vel,
    )


def test_default_ramses_floors_are_the_same_gas_in_every_unit_system():
    """smallr, smallc by default: 1e-10 in Arepo units and without units, converted to any other cfg.units."""
    from dataclasses import replace

    from luna.setup.hydro import hydro_floors
    from luna.template_config import Config
    from luna.units import UnitSystem, arepo_unit_system

    base = replace(Config(), preserve_face_states=True)
    assert hydro_floors(base) == (1e-10, 1e-10)  # units off: unchanged
    assert hydro_floors(replace(base, units=arepo_unit_system())) == (
        1e-10,
        1e-10,
    )  # Arepo: bitwise unchanged
    A = arepo_unit_system()
    cgs = UnitSystem(1.0, 1.0, 1.0)
    r, c = hydro_floors(replace(base, units=cgs))
    assert abs(r / (1e-10 * A.UnitDensity_in_cgs) - 1) < 1e-15 and abs(c / 1e-5 - 1) < 1e-15
    assert hydro_floors(replace(base, units=cgs, hydro_smallr=3.0, hydro_smallc=2.0)) == (3.0, 2.0)
    replace(base, units=cgs).validate()


def test_floored_primitives_are_unit_covariant_with_the_default_floors():
    """cons_to_prim_floored with the default floors of two unit systems 2^k apart: the same state, bit for bit."""
    from dataclasses import replace

    from luna.hydro.conversions import cons_to_prim_floored, prim_to_cons
    from luna.setup.hydro import hydro_floors
    from luna.template_config import Config
    from luna.units import arepo_unit_system

    base = replace(Config(), preserve_face_states=True)
    U2 = _arepo_pow2(10, -27, 17)  # density x 2^57, velocity x 2^-17 in code numbers
    a, b = 2.0**57, 2.0**-17
    rng = np.random.default_rng(9)
    rho = 10.0 ** rng.uniform(-13, -7, 4000)  # straddles smallr = 1e-10
    v = rng.normal(0.0, 1.0, 4000)
    P = rho * 10.0 ** rng.uniform(-24, 2, 4000)  # straddles smalle rho
    W = np.stack([rho, v, P])  # 1-D: (rho, v, P)
    U = np.asarray(prim_to_cons(jnp.asarray(W), GAMMA))
    sA = hydro_floors(replace(base, units=arepo_unit_system()))
    s2 = hydro_floors(replace(base, units=U2))
    ref = np.asarray(cons_to_prim_floored(jnp.asarray(U), GAMMA, *sA))
    us = np.array([a, a * b, a * b * b])[:, None]
    ws = np.array([a, b, a * b * b])[:, None]
    out = np.asarray(cons_to_prim_floored(jnp.asarray(U * us), GAMMA, *s2)) / ws
    assert np.any(ref[0] != rho)  # the floor fires
    assert np.array_equal(out, ref)


def _m82_g(units, L):
    """The M82 kick's g on a 16^3 box of side L (code units), in code units."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from luna.sources import external_gravity
    from tests._helpers import accuracy_cfg

    n = 16
    cfg = accuracy_cfg(
        test_problem="Sedov-Blast-3D",
        SPATIAL_DIMENSION=3,
        Nx=n,
        Ny=n,
        Nz=n,
        Lx=L,
        Ly=L,
        Lz=L,
        BOUNDARY=1,
        m82_use_external_gravity=True,
        units=units,
    )
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1, 1), ("x", "y", "z"))
    apply = external_gravity.setup_external_gravity(
        cfg, NamedSharding(mesh, P(None, "x", "y", "z")), False
    )["apply"]
    U = jnp.zeros((5, n, n, n)).at[0].set(1.0).at[4].set(1.0)
    return np.asarray(apply(U, 1.0))[1:4]


def test_m82_gravity_follows_cfg_units():
    """The same 4 kpc box in Arepo units, in Arepo units 2^k apart (bit for bit) and in pc (round-off)."""
    from luna.units import UnitSystem, arepo_unit_system

    A = arepo_unit_system()
    ref = _m82_g(A, 4.0)
    k_len, k_vel = 10, -3
    g2 = _m82_g(_arepo_pow2(k_len, 5, k_vel), 4.0 * 2.0**-k_len)
    assert np.array_equal(g2 * 2.0 ** (2 * k_vel - k_len), ref)
    pc = UnitSystem(A.UnitLength_in_cm / 1000.0, A.UnitMass_in_g / 1e10, A.UnitVelocity_in_cm_per_s)
    g_pc = _m82_g(pc, 4000.0) * 1000.0  # (km/s)^2/pc -> (km/s)^2/kpc
    assert np.max(np.abs(g_pc - ref)) / np.max(np.abs(ref)) < 1e-13


def _m82_ic(units, L, n=16):
    from luna.ic_generation.m82_disk_3d import m82_disk_3d
    from tests._helpers import accuracy_cfg

    cfg = accuracy_cfg(
        test_problem="M82-Disk-3D",
        SPATIAL_DIMENSION=3,
        Nx=n,
        Ny=n,
        Nz=n,
        Lx=L,
        Ly=L,
        Lz=L,
        BOUNDARY=1,
        units=units,
    )
    return np.asarray(m82_disk_3d(cfg))


def test_m82_disk_ic_follows_cfg_units():
    """The M82 disk in Arepo units and in Arepo units 2^k apart: the same gas, bit for bit."""
    from luna.units import arepo_unit_system

    ref = _m82_ic(arepo_unit_system(), 8.0)
    kl, km, kv = 10, 5, -3
    a, b = 2.0 ** (3 * kl - km), 2.0**-kv  # code density and velocity factors
    out = _m82_ic(_arepo_pow2(kl, km, kv), 8.0 * 2.0**-kl)
    s = np.array([a, a * b, a * b, a * b, a * b * b])[:, None, None, None]
    assert np.array_equal(out / s, ref) and np.any(ref[1] != 0)
