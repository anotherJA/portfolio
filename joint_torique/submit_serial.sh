#!/bin/bash
# Un seul job. Lancer depuis le dossier du code :
#   sbatch submit_serial.sh                      (main.py)
#   SCRIPT=validate.py sbatch submit_serial.sh
#SBATCH -J joint_torique_serial
#SBATCH -o serial_%j.out
#SBATCH -e serial_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=common
#SBATCH --qos=normal
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fenicsx-clean
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg SLURM_MPI_TYPE=pmi2

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# À la fin du job, les logs vont dans le dossier de résultats du calcul (results/logs s'il n'y en a pas)
ranger_logs() {
    dest=$(cat ".run_dir_$SLURM_JOB_ID" 2>/dev/null) || dest="results/logs"
    mkdir -p "$dest" && mv "serial_$SLURM_JOB_ID.out" "serial_$SLURM_JOB_ID.err" "$dest"/
    rm -f ".run_dir_$SLURM_JOB_ID"
}
trap ranger_logs EXIT

srun python "${SCRIPT:-main.py}"
