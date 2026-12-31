#!/bin/bash
# Charge utile de submit_sweep.sh (ne pas lancer à la main).
set -euo pipefail
: "${CODE_DIR:?}" "${OUT_DIR:?}" "${MODE:?}"

module purge 2>/dev/null || true
set +u
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-fenicsx-clean}"
set -u
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Cache de compilation (FFCx) propre à chaque tâche : les tâches du tableau ne se bloquent plus mutuellement
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/fenics_${SLURM_ARRAY_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$XDG_CACHE_HOME"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg SLURM_MPI_TYPE=pmi2

cd "$CODE_DIR"
case "$MODE" in
    case)    srun python main_sweep.py --out "$OUT_DIR" --case "$SLURM_ARRAY_TASK_ID" ;;
    collect) srun python main_sweep.py --out "$OUT_DIR" --collect ;;
    *)       echo "MODE inconnu : $MODE" >&2; exit 2 ;;
esac
