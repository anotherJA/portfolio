#!/bin/bash
#SBATCH -J sweep_submit
#SBATCH -o slurm-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --partition=common
#SBATCH --qos=normal
# Balayage en parallèle sur SLURM (tableau de jobs puis agrégation).
#   sbatch submit_sweep.sh       (depuis le dossier du code ; ./submit_sweep.sh marche aussi)
#   MAX_PARALLEL=4 TIME=08:00:00 ./submit_sweep.sh
# Réglages : PARTITION QOS CPUS MEM TIME MAX_PARALLEL CONDA_ENV CONDA_SH RESULTS_ROOT MAIL_USER
set -euo pipefail
# Sous sbatch, le script est copié dans /var/spool/slurmd : le dossier du code est alors celui d'où l'on a soumis.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    CODE_DIR=${SLURM_SUBMIT_DIR:?}
else
    CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fi
PARTITION=${PARTITION:-common}
QOS=${QOS:-normal}
CPUS=${CPUS:-2}
MEM=${MEM:-16G}
TIME=${TIME:-08:00:00}
MAX_PARALLEL=${MAX_PARALLEL:-10}
CONDA_ENV=${CONDA_ENV:-fenicsx-clean}
CONDA_SH=${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}
RESULTS_ROOT=${RESULTS_ROOT:-$CODE_DIR/results}
MAIL_USER=${MAIL_USER:-}

NAME=$(basename "$CODE_DIR")
OUT_DIR="$RESULTS_ROOT/$(date +%Y-%m-%d)/${NAME}_sweep_$(date +%H%M%S)"
mkdir -p "$OUT_DIR/log"
cp "$CODE_DIR/parameters.py" "$OUT_DIR/parameters.py"

# conda utilise des variables non définies : pas de "set -u" pendant l'activation
set +u
source "$CONDA_SH"
conda activate "$CONDA_ENV"
set -u
N_CASES=$(cd "$CODE_DIR" && python -c "import main_sweep as m; print(len(m.CASES))")

unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE SLURM_CPUS_PER_TASK SLURM_ARRAY_TASK_ID
MAIL_OPTS=()
[ -n "$MAIL_USER" ] && MAIL_OPTS=(--mail-user="$MAIL_USER" --mail-type=FAIL)
export CODE_DIR OUT_DIR CONDA_ENV CONDA_SH

CASE_JOB=$(MODE=case sbatch --parsable \
    --array="0-$((N_CASES - 1))%$MAX_PARALLEL" \
    --partition="$PARTITION" --qos="$QOS" \
    --nodes=1 --ntasks=1 --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" \
    -J "${NAME}_case" -o "$OUT_DIR/log/case_%a_%A.out" -e "$OUT_DIR/log/case_%a_%A.err" \
    ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"} "$CODE_DIR/job_sweep.sh")

AGG_JOB=$(MODE=collect sbatch --parsable \
    --dependency="afterany:${CASE_JOB}" --kill-on-invalid-dep=no \
    --partition="$PARTITION" --qos="$QOS" \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G --time=00:30:00 \
    -J "${NAME}_collect" -o "$OUT_DIR/log/collect_%j.out" -e "$OUT_DIR/log/collect_%j.err" \
    ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"} "$CODE_DIR/job_sweep.sh")

echo "Tableau $CASE_JOB ($N_CASES cas), agrégation $AGG_JOB"
echo "Résultats : $OUT_DIR"

# Log de ce job de soumission : rangé avec les autres
if [ -n "${SLURM_JOB_ID:-}" ]; then
    mv "$CODE_DIR/slurm-$SLURM_JOB_ID.out" "$OUT_DIR/log/" 2>/dev/null || true
fi
