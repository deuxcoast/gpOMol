#!/bin/bash
# Rerun the 200,000 row of Table 1 (product kernel, seed 42, 800 test points).
# Perlmutter batch job. Submit from the repo root:
#
#     sbatch submit_table1_200k.sh
#
# Same settings as the original August 2026 run. Expected: prior mean R2 0.7734,
# GP R2 0.8051, kernel contribution +0.0317. That run took ~23 min for the embeddings
# and ~1 h 45 min for the GP and its 800 posterior variances.
#
# Needs cache/materialized_200000.pkl (the 200k molecules, ~1.6 GB), which replaces
# the full train_4M dataset. Unlike submit_product_200k.sh this does not run the
# additive baseline, which Table 1 does not use.

#SBATCH -N 4
#SBATCH -n 16                      # 16 tasks = 16 GPUs = 16 dask workers
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH -G 16
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH -A m4055_g
#SBATCH -J table1_200k
#SBATCH -o table1_200k_%j.out
#SBATCH -e table1_200k_%j.err

set -u
N_WORKERS=16                       # must equal -n above
OUT="cache/product_200k_uq"
PKL="cache/materialized_200000.pkl"

ENV_BIN="${ENV_BIN:-$HOME/.conda/envs/gpomol/bin}"
export PATH="$ENV_BIN:$PATH"
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
cd "$SLURM_SUBMIT_DIR" || exit 1

export MALLOC_TRIM_THRESHOLD_=0
export PYTHONUNBUFFERED=1
export DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=3600s
export DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=3600s
export DASK_DISTRIBUTED__SCHEDULER__WORK_STEALING=False
export DASK_DISTRIBUTED__SCHEDULER__WORKER_SATURATION=1

if [ ! -s "$PKL" ]; then
    echo "ERROR: $PKL is missing; upload it before submitting" >&2
    exit 1
fi
# get_data ignores this cache if it is older than the index file from the checkout
touch "$PKL"

( cd / && python -c "import torch, gpcam, imate, dask, wl_gp2scale" ) || {
    echo "ERROR: $ENV_BIN/python cannot import torch/gpcam/imate/dask/wl_gp2scale" >&2
    exit 1
}
echo "python: $(which python)   commit: $(git rev-parse --short HEAD 2>/dev/null)"

sched="$SCRATCH/scheduler_file_gpOmol_${SLURM_JOB_ID}.json"
rm -f "$sched"

dask scheduler --interface hsn0 --scheduler-file "$sched" &
sched_pid=$!
until [ -f "$sched" ]; do sleep 2; done
echo "scheduler up -> $sched"

srun -n "$N_WORKERS" -o "dask_worker_${SLURM_JOB_ID}.txt" dask worker \
    --memory-limit="30 GiB" --scheduler-file "$sched" \
    --interface hsn0 --nworkers 1 --nthreads 1 &
workers_pid=$!

python -u scripts/product_kernel.py --n 200000 --seeds 42 --mean M1 --nte 800 \
    --kernel-chan wl,geom --workers "$N_WORKERS" --device cuda --diag-sample 1000 \
    --scheduler-file "$sched" --out "$OUT"
rc=$?

if [ $rc -eq 0 ]; then
    python -u scripts/score_percat.py "$OUT"
    # scratch is purged, and that is how the original result was lost
    mkdir -p "$HOME/gpOMol_results" && cp -r "$OUT" "$HOME/gpOMol_results/" \
        && echo "result copied to $HOME/gpOMol_results/"
fi

echo "driver exited with code $rc; tearing down cluster"
kill "$workers_pid" "$sched_pid" 2>/dev/null
rm -f "$sched"
exit $rc
