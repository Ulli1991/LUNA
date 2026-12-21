# Hydro kernel paths: which branch runs, and what it is correct for

The MUSCL-Hancock step has five interacting switches (`spatial_dim`, `order`,
`boundary`, `hydro_fused`, `hydro_recon32`) plus one implicit one (single
device vs `shard_map`). Nothing in the code states which combinations are
valid, so this file does. Originally written 2026-09-18 from
`luna/time_integration/integrators.py` and `luna/hydro/muscl_hancock.py`;
updated 2026-12-02 to match the live 2-ghost `wide` path in `_hydro_paths`.

XLA is the default and the differentiable reference; Pallas (`hydro_kernel`) is the opt-in
production fast path that must agree with it (`docs/ARCHITECTURE.md`, two kernel paths).

## Where each switch is resolved

`luna/time_integration/integrators.py`:

| where | expression | effect |
|---|---|---|
| `create_muscl_hancock_modular_step` | `exact_wrap = (boundary == 0) and (not use_shardmap)` | legacy 1-ghost periodic wrap (used only when `wide=False` and `fused=False`, e.g. direct `muscl_hancock_divergence` calls in AMR tests) |
| `_hydro_paths` | `fused = bool(fused and order >= 1 and spatial_dim == 3 and boundary in (0, 1))` | fused silently falls back to `wide` outside 3D / BC 0-1 |
| `_hydro_paths` | `recon32 = bool(recon32 and order >= 1 and spatial_dim == 3 and not fused)` | mixed precision and fused are MUTUALLY EXCLUSIVE |
| `_hydro_paths` | `wide = bool((not fused) and order >= 1 and spatial_dim in (1, 2, 3) and (boundary in (0, 1, 2) or (boundary == 4 and spatial_dim == 3)))` | **every dense PLM step in 1D/2D/3D takes the 2-ghost `wide` path**, except 1D/2D `boundary == 4` (diode) |
| `_step_inner` / `_step_flux` | `pad_halo_fn(W, boundary, spatial_dim, width=2)` when `fused or wide` | 2-ghost halo on all `fused` and `wide` paths |

Two switches resolve quietly in `_hydro_paths`: asking for `hydro_fused=True` in 1D/2D (or with `boundary` 2/4), or for `hydro_recon32=True` together with `hydro_fused=True`, runs the 2-ghost `wide` path instead (`hydro_recon32` is ignored when `hydro_fused=True`).

From plain arrays, one device, no mesh (`pad_halo_fn=None` is the local `jnp.pad` halo,
`luna/utils/halo_local.py`, bitwise the one-device `shard_map` halo):
`dt_fn, step = create_muscl_hancock_modular_step(None, gamma, 1, 0, dx, dx, dx, 1/dx, 1/dx, 1/dx, 0, 3, 0.4); U = step(U, dt_fn(U))`

## What each path does at a face

"Telescopes" means the two shards sharing a face compute the *same* flux for
it, so the flux sum cancels exactly and mass/momentum/energy are conserved to
machine precision across the seam.

| path | interior face | seam face (shard/periodic) | order at seam | telescopes |
|---|---|---|---|---|
| `first_order_divergence` (`ORDER=0`) | cell-centred pair | cell-centred pair | 1 | YES - piecewise-constant needs no reconstruction, so both sides agree by construction |
| **1D/2D/3D dense PLM, `wide=True`** (`boundary` 0, 1, 2, plus 3D `boundary == 4`; includes `recon32` and `shard_map`) | two reconstructed states | 2-ghost halo reconstructs the ghost ring, so both shards compute identical inputs | **2** | **YES (bitwise equal across shard counts)** |
| **3D `hydro_fused=True`** (2-ghost, `boundary` 0 or 1) | two reconstructed states | 2-ghost halo reconstructs the ghost ring | **2** | **YES** |
| **1D/2D `boundary == 4` (diode, narrow 1-ghost)** | two reconstructed states | reconstructed state on one side vs **raw cell-centred halo** on the other at shard seams; physical diode wall face is 1st-order | **1** | **NO at shard seams** |
| **Direct `muscl_hancock_divergence(..., wide=False)`** (`amr/hydro.py` block updates with 1-ghost block halos) | two reconstructed states | `exact_wrap=True`: periodic 1-block wrap (2nd order, telescopes); `exact_wrap=False`: pairs interior reconstructed face with 1-ghost block halo (AMR refluxing corrects coarse-fine faces) | 2 (`exact_wrap`) / 1 (1-ghost block halo) | YES (`exact_wrap` or after AMR reflux) |

## Practical notes

- **Dense multi-GPU runs (`shard_map`, including `hydro_recon32=True`) now use the 2-ghost `wide` path** in 1D, 2D and 3D for periodic (`0`), zero-gradient (`1`), reflective (`2`), and 3D diode (`4`) boundaries, so shard seams are second order, conservative, and bitwise identical to a single-device run (`tests/test_hydro_hard_sedov_offaxis.py`, `tests/test_hydro_hard_mcnally_kh.py`, `tests/test_outflow_boundary.py`, `tests/test_hydro_wall_conservation.py`). Only 1D/2D `BOUNDARY=4` diode remains on the 1-ghost narrow path.
- **Historical throughput comparison (2026-09-18):** measured at 8 GPUs, FP64, mesh `(2,2,2)`, `hydro_fused` vs unfused was `+4.6%` at a `256^3` tile (`7723` vs `7386` Mcell/s) and `-3.2%` at a `384^3` tile (`7949` vs `8210`). On GPUs today, `hydro_kernel="pallas"` runs the 2-ghost `wide` path in Triton and matches wide XLA bitwise (`tests/test_hydro_pallas_matrix.py`).
- **Separately from all of the above**, plain XLA FP64 at a `512^3` per-GPU tile is corrupted by the XLA `uint32` byte-offset wrap (`5 * 512^3 * 8 = 2^32` at field 4; `docs/history/JUPITER.md:44` and sec.16 of `docs/history/AUDIT_2026-09-16.md`). FP32, `recon32`, and Pallas avoid it.

## 3-D diode (BOUNDARY 4) on the wide path (2026-09-28, branch wall-m3)

The 3-D diode now takes the wide path (and, on a GPU with minmod + HLLC, the
fused Pallas divergence). Its two-layer ghost is the zero-gradient one with
the normal velocity clamped against inflow in BOTH layers
(`halo_exchange_shardmap._fix_face(width=2)`). Before, it stayed on the narrow
path, so a shard seam built its flux from different states on the two sides
(audit 2026-09-26 M13): a 2-shard run differed from one device. Now 2 and 8
shards equal one device to 0 in `tests/test_outflow_boundary.py`. Periodic
and zero-gradient paths are untouched. 1-D/2-D diode stays narrow.

## Reflective (BOUNDARY 2) on the wide path (2026-10-06)

The narrow path paired the raw cell-centred ghost with the reconstructed,
predicted interior state at a wall face, so HLLC let mass through: |dM|/M
4.9e-4 (1D 256), 4.4e-3 (2D 32^2), 2.9e-3 (3D 16^3), and Woodward-Colella lost
2e-4 of its mass at 1024. BOUNDARY 2 now takes the wide path with two mirrored
ghosts (`halo_local`: `jnp.pad(mode="symmetric")`; `halo_exchange_shardmap`:
the edge slab flipped on boundary shards), normal velocity negated in both. The
wall face then pairs exact mirror states: mass, energy and momentum to
round-off, and N shards equal one device to 0 in 1D-3D
(`tests/test_hydro_wall_conservation.py`).

## Pallas divergence (`hydro_kernel`)

`luna/hydro/muscl_hancock_pallas.py` runs the wide (2-ghost) step in 1-D, 2-D or 3-D as Triton
kernels. Each program owns a tile of cells and computes, in registers, the limited slopes, the
half-step predictor at the cell and its 2 ndim neighbours, the 2 ndim face fluxes and dU. The two
cells sharing a face compute it from the same inputs with the same code, so the fluxes still
telescope. The per-cell code is XLA's: `slopes.slope_limiter` (minmod, MC, van Leer),
`jacobian.primitive_jacobian_rows_*` and `fluxes._hllc_core` / `_hll_core`, so under Triton the
kernels equal the XLA wide step **bitwise** in every dimension, limiter, solver and precision
(A100, 2026-10-12/14, `tests/test_hydro_pallas_matrix.py`); the CPU interpreter rounds a few cells
differently (XLA CPU contracts FMAs per expression), <= 2e-16 (FP64) / 6e-8 (FP32) of max|dU|.
Precisions: the state's dtype (FP64 or FP32) or, in 3-D only (as XLA), recon32 (slopes,
predictor and face states in FP32, cast up before the solver; fluxes and dU in FP64). Passive
scalars (HLLC only, their flux is upwind of the contact) in every dimension.

`hydro_kernel='pallas'` refuses, never falls back: `unsupported()` names what it cannot run,
`select()` raises `NotImplementedError` with it in the step factory, and `Config.validate()` says
the same before any work. Refused: autodiff (no VJP; the adjoint differentiates XLA), ORDER=0,
`hydro_fused=True` (XLA's fused kernel), `limiter_tangent_eps` (an autodiff tangent), recon32
outside 3-D, the narrow one-ghost path (BOUNDARY 4 in 1-D/2-D), HLL with passive scalars, and AMR
(its runner's hydro is XLA). `'auto'` takes Pallas on a GPU where it can and XLA elsewhere,
quietly. Before 2026-10-12 `'pallas'` silently ran XLA for 1-D, 2-D and MC/van Leer.

On NVIDIA (no passive scalars, 2-D and 3-D) `divergence` runs two kernels (`split=None` resolves
to that; `split=False` forces the fused one): pass A writes the predictor W_half once per cell on
the (N+2)^ndim region (its last tile shifted back to stay in bounds), pass B recomputes the slopes
from W_pad and does the faces and dU. Same arithmetic, bitwise under Triton. +ndim+2 fields of
(N+2)^ndim in the reconstruction dtype; 3-D full step 1.15-1.3x the fused kernel on an A100, Sedov
512^3 FP64 835 -> 1108 Mcell/s on one GPU; 2-D divergence 1.2x (FP64) / 1.04x (FP32) at 4096^2.
1-D stays fused: split is 0.93x (FP64) / 0.6x (FP32) at 2^24 cells (memory-bound). AMD and passive
scalars keep the fused kernel: unmeasured there. Tiles (`FUSED_TILE`, `SPLIT_TILE`) give one cell
per thread on NVIDIA (num_warps = cells / 32); every tile is bitwise the same.

Production step on one A100 (2026-10-14, Sedov-like, BOUNDARY 1, Mcell/s Pallas / XLA,
`tools/bench_hydro_roofline.py` with DIM, LIMITER; `docs/history/CODE_NOTES.md`):

| | FP64 minmod / MC / VL | FP32 minmod / MC / VL |
|---|---|---|
| 1-D 2^24 | 3237/3424, 3014/3372, 2886/3358 | 5927/4392, 6225/4488, 6016/4590 |
| 2-D 4096^2 | 2082/1985, 1910/1882, 1526/1955 | 4466/3050, 4065/3016, 4359/3026 |
| 2-D 8192^2 | 2067/1964, 1913/1888, 1618/1943 | 4593/2856, 4339/2817, 4299/2843 |
| 3-D 256^3 | 1194/735, 1064/723, 886/709 | 2334/1341, 2269/1363, 2547/1341 |

3-D recon32 256^3: 1414/906, 1411/901, 1417/902. In 1-D and 2-D FP64 Pallas is no faster than
XLA (0.8-1.05x; van Leer's FP64 division, recomputed for 3 slopes per axis in pass B, costs most);
its gain there is FP32 (1.3-1.6x) and memory.

## Opt-in robustness switch: `preserve_face_states` (2026-10-19)

Default False; off, the step traces no new op (bitwise main's, `docs/history/CODE_NOTES.md`).

- **`preserve_face_states`**: mini-ramses's positivity floors with `hydro_smallr`, `hydro_smallc` (code
  units; by default 1e-10 in Arepo units converted to `cfg.units`, the same gas in every unit system,
  `units.ramses_floors`): floored primitives (`conversions.cons_to_prim_floored`, also for the CFL dt), the face trace
  guard and the Riemann-input floors (`slopes.ramses_face`, switched by `slopes.face_guard_fn`). Every dense
  path: 3-D narrow/wide/fused, face mass fluxes, `domain_face_fluxes_3d`, 1-D/2-D, Pallas fused and split
  (`_face` with the cell centres `W(p)`, `W(q)`). U is not floored. Refused with AMR and ORDER=0.

## Unphysical face states (audit C8)

Every dense path (XLA 1-D/2-D/3-D, fused, wide, narrow; Pallas fused and split) applies
`slopes.face_rule` to each predicted face state: rho <= 0 or p <= 0 becomes NaN (default, the run stops,
`setup/face_report.py`) or, with `allow_first_order_faces=True`, the cell-centre state. The RAMSES floors
(`preserve_face_states`) come after it. With `face_report=True` the step also returns the per-shard count of
such face states, the count of floored ones, and the first 8 cells per shard (global indices); XLA records the
masks (`slopes.recording_faces`); Pallas writes an int8 bitmask per cell (bit 2 d: the +d face, 2 d + 1: the -d
face). The AMR face paths (`amr/hydro.block_face_fluxes`, replicated and sharded) apply the same rule
(`AMRConfig.allow_first_order_faces`) and send a report through `jax.debug.callback`, only on a call with such a
face; the AMR runner reads it after each chunk (`setup/face_report.flush_amr`). The differentiable rollout cannot
report: `Config.validate` refuses `allow_first_order_faces` with `autodiff_mode`, so a refused face there is a
NaN loss.
