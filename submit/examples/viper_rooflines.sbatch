#!/bin/bash -l
#SBATCH -J viper_roof
#SBATCH -o slurm_logs/viper_roof.%j.out
#SBATCH -e slurm_logs/viper_roof.%j.err
#SBATCH --partition=apu --constraint=apu
#SBATCH --nodes=1 --ntasks-per-node=1 --cpus-per-task=24 --gres=gpu:1 --mem=120000
#SBATCH --time=02:00:00
# Single-APU (AMD MI300A) hydro & gravity rooflines for the LUNA code paper
# (post-920df2b vs pre-920df2b). Submit from the LUNA repo root on Viper:
#   mkdir -p slurm_logs && sbatch submit/examples/viper_rooflines.sbatch
set -uo pipefail
module purge
module load rocm/7.2 gcc/14
source "${LUNA_VENV:-$HOME/venv_jax_rocm7.2_j1011}/bin/activate"

WT="${LUNA_TREE:-$SLURM_SUBMIT_DIR}"
OUT="${ROOF_OUT:-/ptmp/$USER/luna_roofline_viper_$SLURM_JOB_ID}"
mkdir -p "$OUT"
export PYTHONPATH="$WT/src:$WT"
export PYTHONUNBUFFERED=1
export JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$WT" || exit 1

echo "=== START viper_rooflines host=$(hostname) job=$SLURM_JOB_ID commit=$(git rev-parse --short HEAD) $(date -Iseconds) ==="
rocm-smi --showproductname --showmeminfo vram 2>/dev/null || true

echo "=== 1. Single-APU 3D Hydro Roofline (32..512, fp32/mixed/fp64, lim=0 & lim=1, xla vs pallas) ==="
for lim in 0 1; do
  for prec in fp32 mixed fp64; do
    echo "--- viper_hydro lim=$lim prec=$prec ---"
    SIZES=32,64,128,256,384,512 REPS=20 BOUNDARY=0 LIMITER=$lim PRECISION=$prec \
      OUT="$OUT/mi300a_hydro_${prec}_lim${lim}.csv" \
      python -u tools/bench_hydro_roofline.py
  done
done

echo "=== 2. Fused step+dt Production Runner (sedov3d_run 60 steps, 256^3 & 512^3) ==="
for side in 256 512; do
  for lim in 0 1; do
    for cfg in "fp32:0:0" "mixed:1:1" "fp64:1:0"; do
      IFS=':' read -r tag x64 r32 <<< "$cfg"
      echo "--- viper_runner side=$side lim=$lim prec=$tag ---"
      python -u -m scripts.validation.runs.sedov3d_run nx=$side ORDER=1 LIMITER=$lim riemann_solver=hllc \
        enable_x64=$x64 hydro_recon32=$r32 hydro_kernel=pallas write_snapshots=0 enable_diagnostics=0 \
        max_steps=60 output_cadence=20 output_dir="/tmp/vp_run_${SLURM_JOB_ID}_${side}_${lim}_${tag}" 2>&1 | \
        grep -E "(perf = |Performance after step 1|mem = |FAILED|Error)"
      rm -rf "/tmp/vp_run_${SLURM_JOB_ID}_${side}_${lim}_${tag}"
    done
  done
done

echo "=== 3. Single-APU Dense PM Gravity Roofline (32..512, 1-part/cell 100 Mpc/h unigrid, matches scaling_plots_jupiter.py) ==="
for nx in 32 64 128 256 512; do
  IC_TMP="/tmp/vp_unigrid_${SLURM_JOB_ID}_${nx}.hdf5"
  python -c "
import h5py, numpy as np
nx = $nx; box = 100.0; dx = box / nx
rng = np.random.default_rng(42)
g = (np.arange(nx, dtype=np.float32) + 0.5) * dx
X = np.stack(np.meshgrid(g, g, g, indexing='ij'), axis=-1).reshape(-1, 3)
X = np.mod(X + rng.normal(0.0, 0.05 * dx, X.shape).astype(np.float32), box)
with h5py.File('$IC_TMP', 'w') as f:
    h = f.create_group('Header')
    h.attrs['BoxSize'] = box; h.attrs['Time'] = 0.02; h.attrs['Redshift'] = 49.0
    h.attrs['Omega0'] = 0.3; h.attrs['OmegaLambda'] = 0.7; h.attrs['HubbleParam'] = 0.7
    p = f.create_group('PartType1')
    p.create_dataset('Coordinates', data=X)
    p.create_dataset('Masses', data=np.full(nx**3, 1.0, dtype=np.float32))
"
  echo "--- viper_pm_grav nx=$nx ---"
  python -u -m scripts.validation.runs.gravity_roofline ic="$IC_TMP" nx=$nx reps=20
  rm -f "$IC_TMP"
done

echo "=== 4. Single-APU Block-AMR Gravity Roofline (32..512, FP64 & FP32) ==="
for nx in 32 64 128 256 512; do
  echo "--- viper_grav_fp64 nx=$nx ---"
  python -u -m scripts.validation.runs.gravity_blocks_roofline nx=$nx pdims=1,1,1 reps=20
  echo "--- viper_grav_fp32 nx=$nx ---"
  python -u -m scripts.validation.runs.gravity_blocks_roofline nx=$nx pdims=1,1,1 reps=20 fp32=True
done

echo "=== DONE viper_rooflines $(date -Iseconds) ==="
