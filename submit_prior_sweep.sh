#!/bin/bash
# Sparsity-prior strength sweep at 200k on the CLUSTER subset. Perlmutter batch job.
#
#     sbatch submit_prior_sweep.sh                                  # PROBE (20k, short)
#     PROBE=0 sbatch submit_prior_sweep.sh                          # the real 200k sweep
#     PROBE=0 STRENGTHS="1000" sbatch submit_prior_sweep.sh         # add one point later
#
# WHAT THIS MEASURES. The likelihood wants a DENSE covariance here -- every informative
# family's radius optimum sits at 81-100% block density, worth +58 to +1344 nats per
# family. So the trained sparsity comes entirely from the prior, and the prior's strength
# decides the answer. This sweeps that strength and reports radius, R^2 and CRPS skill
# against it, which is the position paper's sec 7 question stated as a measurement.
#
# THE SUBSET IS A CLUSTER SAMPLE, NOT A UNIFORM DRAW, and that is the point of running it
# here rather than reusing the existing 200k. A uniform 200k of 4M keeps 5% of the points,
# thinning every neighbourhood by 20x, so the radius that yields 200 neighbours in the
# subsample is not the radius that yields 200 at the target and any real sparsity is
# hidden -- the subsample is sparse because we made it sparse. `data.cluster_indices`
# sources whole (formula, charge, spin) groups from data_exploration's cluster sample.
#
# RUN THE PROBE FIRST. Each strength is a FULL MCMC CHAIN: n_updates sweeps x 2 blocks,
# every proposal a complete sparse covariance rebuild, plus one predict pass to score it.
# At 20k a chain runs in minutes; at 200k nobody here has measured it, and the sweep is
# four chains. The probe reports s/eval so the real job can be sized instead of guessed.
#
# IT IS RESUMABLE BY DESIGN. Each strength writes its own file and is skipped if present,
# so a job that hits the wall clock can simply be resubmitted -- it will pick up at the
# next strength rather than repeating chains that already finished.

#SBATCH -N 4
#SBATCH -n 16
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH -G 16
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 12:00:00
#SBATCH -A m4055_g
#SBATCH -J prior_sweep
#SBATCH -o prior_sweep_%j.out
#SBATCH -e prior_sweep_%j.err

set -u
N_WORKERS=16
PROBE="${PROBE:-1}"

if [ "$PROBE" = "1" ]; then
    N_MOL=20000; NUPD=60; NTE=200; STRENGTHS="${STRENGTHS:-10 1000}"
    OUT="cache/prior_sweep_probe"
    echo "=== PROBE: n=$N_MOL, $NUPD sweeps, strengths [$STRENGTHS] -> $OUT ==="
    echo "=== check s/eval and the 'at bound' column, then rerun with PROBE=0 ==="
else
    N_MOL="${RUN_N:-200000}"; NUPD="${NUPD:-400}"; NTE=800
    STRENGTHS="${STRENGTHS:-1 10 100 1000}"
    OUT="cache/prior_sweep_200k"
fi
SEED="${SEED:-42}"
PRIOR_NBRS="${PRIOR_NBRS:-200}"

ENV_BIN="${ENV_BIN:-$HOME/.conda/envs/gpomol/bin}"
export PATH="$ENV_BIN:$PATH"
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
cd "$SLURM_SUBMIT_DIR"

export MALLOC_TRIM_THRESHOLD_=0
export PYTHONUNBUFFERED=1
export DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=3600s
export DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=3600s
export DASK_DISTRIBUTED__SCHEDULER__WORK_STEALING=False
export DASK_DISTRIBUTED__SCHEDULER__WORKER_SATURATION=1

( cd / && python -c "import torch, gpcam, imate, dask, wl_gp2scale" ) || {
    echo "ERROR: $ENV_BIN/python cannot import torch/gpcam/imate/dask/wl_gp2scale" >&2
    exit 1
}
# The cluster subset needs the 4M census parts, which live in the repo's
# data_exploration/cache. Fail here rather than after the cluster is up.
python - <<'PY' || exit 1
import os, sys
from wl_gp2scale.data import CLUSTER_SAMPLE
if not os.path.exists(CLUSTER_SAMPLE):
    sys.exit(f"ERROR: no cluster sample at {CLUSTER_SAMPLE}; run\n"
             f"  python -m data_exploration.geom_sample --sample clusters "
             f"--n 200000 --workers 8")
import glob
if not glob.glob("data_exploration/cache/census_parts/shard_*.npz"):
    sys.exit("ERROR: no census parts; the (formula, charge, spin) group key is "
             "recomputed from them. Run `python -m data_exploration.census`.")
print("cluster sample and census parts present")
PY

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

python -u scripts/prior_sweep.py \
    --n "$N_MOL" --seed "$SEED" --sampling cluster \
    --strengths $STRENGTHS --prior-neighbors "$PRIOR_NBRS" \
    --n-updates "$NUPD" --nte "$NTE" \
    --workers "$N_WORKERS" --device cuda \
    --scheduler-file "$sched" --out "$OUT"
rc=$?

echo "driver exited with code $rc; tearing down cluster"
kill "$workers_pid" "$sched_pid" 2>/dev/null
rm -f "$sched"
exit $rc
