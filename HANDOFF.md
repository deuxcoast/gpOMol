# Handoff prompt

Paste the block below to start a fresh session.

---

Continuing the gpOMol project (`wl_gp2scale`: exact gp2Scale GP on OMol25).

Read the memory index, then these in order:

  1. `omol25-position-paper-goals`        — why this project exists
  2. `crps-skill-and-percat-sv`           — THE METRIC THE PAPER REPORTS, and the one lever that moved it
  3. `percat-radius-and-likelihood-gate`  — the training gate, CORRECTED 2026-08-06
  4. `sparsity-not-discovered`            — the evidence behind the block mask

FRAMING, AND IT HAS CHANGED. The paper is **not** a GP-vs-GNN comparison. It is about
**scaling an exact GP to a 4M-structure molecular dataset with meaningful
uncertainties**, reporting accuracy, MSE and CRPS. Judge proposals against that, not
against beating a GNN. Several sessions were spent optimising a σ*-vs-dist-to-NN gap
that is a model-selection diagnostic, not a paper result — don't reopen it.

WHERE WE ARE. 200k runs clean on Perlmutter: GP R² 0.7469 on 40k test points, build
247 s, 800 variance solves at 7.45 s/pt, zero solver failures. Calibration is good
(cov95 0.955 at 20k). The open weakness is **sharpness**: the GP's per-point σ is worth
only a few percent of CRPS over a single constant variance, and a plain dist-to-NN
baseline gets more. Per-family signal variance is the one lever that moved it — CRPS
skill 1.42% → 2.99%, paired +1.57 at t=12.3, free on accuracy, PSD-free.

## TASK 1: train the radii under a sparsity prior  (IN PROGRESS)

Retargeted 2026-08-12, away from the Gibbs kernel. Train the STATIONARY Wendland cutoff
radii, on a CLUSTER-sourced 200k subset, under a box prior with a gamma inside it.
`wl_gp2scale/train_mcmc.py` already trained exactly those radii under box bounds, so the
work was the prior and the data path. Both landed:

* **The gamma prior** (`nnz_budget_prior` now returns a density, not 0.0). The box was
  never a sparsity prior -- flat inside, so the likelihood decides alone, and it wants
  dense. Strength is specified in **NATS PER DOUBLING** of the radius, not as a shape,
  because the natural-looking shapes are useless here: the penalty is (k-1)(ln u - u + 1),
  so k=3 charges **0.6 nats** to double the support against a likelihood measured wanting
  **+58 to +1344 nats per family**. Specified by shape this prior would look configured
  and behave flat, and the chain would silently return the dense answer.
  `scripts/test_gamma_prior.py` guards it (7 tests).
* **Cluster sampling** (`data.cluster_indices`, `get_data(sampling="cluster")`). A uniform
  200k of 4M thins every neighbourhood 20x, so the radius yielding 200 neighbours in the
  subsample is not the one that yields 200 at the target. Sources whole
  (formula, charge, spin) groups from `data_exploration`'s existing cluster sample.
  **The group key is not in that file** -- `row` is the census row index, all distinct, so
  using it makes every structure its own group and the trimming degenerates into the
  uniform draw. Recomputed from the census: 44,054 real groups, mean size 4.5.
* **The sweep** (`scripts/prior_sweep.py`, `submit_prior_sweep.sh`). Strength is swept, not
  chosen, because it is the number that decides the answer. Reports radius, R^2, CRPS
  skill and coverage against strength; resumable per strength; one shared featurisation.

NEXT: run it. `PROBE=1 sbatch submit_prior_sweep.sh` first -- nobody has measured s/eval
for a chain at 200k, and the sweep is four of them. Smoke-tested end to end at n=2000
(plumbing only: at 8 sweeps the chain has not moved off its seed, so both strengths
returned the same radius).

TWO THINGS TO WATCH, both consequences of the cluster subset:

* Its family mix is NOT the uniform subset's -- metal_complexes 28.9%, reactivity 22.1%,
  trans1x 0.1% -- and at small n some families vanish entirely. Residual variance came out
  45.4 at n=2000 against ~10.8 for the uniform 20k. **Numbers from this subset are not
  comparable to the existing 20k/200k results**, and `jitter`/`sv` defaults tuned on those
  will be wrong here.
* **The premise is still unverified.** The cheap metadata check does not demonstrate the
  density gain: WL depth-3 duplicate rate is 0.100 in the cluster sample against 0.087 in
  the stratified one, and the two draws differ in other ways (the cluster draw caps groups
  at 32, the stratified one has clusters up to 231). The real test is the k-NN distance
  distribution in the wl+geom embedding, which needs both 200k samples featurised. Worth
  doing as the first thing in the sweep job, since it decides whether cluster sampling was
  worth the incomparability it costs.

ALSO STILL OPEN, from the superseded Gibbs work (`scripts/train_gp.py`, kept):
**maximum likelihood drives the observation noise to ~0** against production's 4.30
variogram nugget, and it is not a flat direction -- forcing the nugget back costs 136 nats
on biomolecules. The likelihood implementation is verified against a direct Cholesky to
1e-12, so this is real. Noise is ~33% of the predictive variance and has never been fitted.
This is the same "maximising marginal likelihood is the wrong objective for calibrated
uncertainty" pattern the radius work already hit, now on the noise, and it has not been
scored against held-out CRPS yet.

## TASK 2: is the cross-family block mask justified?  ANSWERED: YES

`scripts/block_mask.py`. The evidence against the mask was all descriptor GEOMETRY
(1.22x overlap, unimodal k-NN, 30% of cross pairs closer than the typical within pair).
The mask is a claim about COVARIANCE -- that two molecules from different families have
zero residual covariance however close they sit. Different claim, never tested, and
close-but-uncorrelated is exactly where heavy overlap and a correct mask coexist.

**Stage 1, the covariance itself**, binned by the kernel's own support coordinate, using a
pair CORRELATION rather than a semivariogram (gamma never plateaus on this residual -- it
climbs to 3.4-3.9x its nominal sill because far pairs are pairs of high-variance points, so
normalising by a far-bin "sill" divides by a selection effect). Cross-family covariance is
REAL: +0.0198 against a far-pair reference of +0.0006. But it is 2/3 of the within-family
+0.0293, it is 61% of the pairs, and it sits in the wrong place -- the covariance lives at
t < 0.5 where within-family pairs outnumber cross ones 6:1.

**Stage 2, end to end**, dense and exact so the sparse solver is not a difference between
arms. At MATCHED density the mask wins **+0.0137 +- 0.0008 R^2** and **+0.26 +- 0.015**
scale-free CRPS skill points, paired within seed over 3 seeds. Dropping the mask and paying
**2.29x** the density recovers only +0.0054 R^2.

Two confounds controlled, because either alone fakes the favourable answer: M1 has no
per-family intercept, and residual variance spans 8.2x. Removing both moves the
cross/within correlation ratio 0.27 -> 0.48 -> 0.68, so most of the mask's apparent case in
the raw statistic is a mean-model deficiency. But the end-to-end win is NOT that: removing
the intercept first changes it by 0.0005.

So the mask stays, on evidence: at equal cost, support is better spent within families. It
also keeps free PSD, exact block-separable likelihood profiling, and the sparsity 4M needs.
The paper should still say plainly that the model is ten independent per-family GPs.

## Gated out — do NOT reopen

* **GNN descriptors.** Closed with Marcus after a full screen (PR #62). A learned
  embedding gives 2.2× better k-NN prediction but no better near-neighbour resolution
  (g(1) 0.6195 vs our 0.6158), worse drift, and its σ* advantage is present on random
  splits and gone on held-out chemistry.
* **More PLS rank / different metrics.** The nugget floor is ~0.61 at g(1) and rank
  flattens by ~28 dims/channel. L1, L0.5 and L∞ all lose on the axis that matters.
* **The WL subtree kernel at scale** (density is scale-invariant), **M0 at scale**
  (−0.36 R²), **PCA/unsupervised compression for the kernel**, **the §4.3 bump kernel**.

## Process rules that have cost time

* Smoke-run every batch on ONE seed at n=2000 before launching a sweep.
* Check the scorer's `loaded N arms` line — a missing arm produces a plausible wrong
  number, not an error.
* **Never quote a metric computed with different parameters as a baseline.** g(k) is not
  scale-free; a hardcoded baseline from a different sample size made a GNN look 0.12
  better than it was, and the number was reported three times at three magnitudes before
  being caught.
* 20k is for SCREENING, scale is for CONFIRMING. wl×strain looked like a win at 20k over
  6 seeds and the advantage was gone by 80k.
* **Cache filenames must carry every axis that changes the contents.** `get_data` keyed
  `mean_model_{n}` and `y_residual_{n}` on n alone, so the first cluster-sampled run
  silently overwrote the uniform run's mean model. Caught only because git flagged two
  modified files after a smoke test -- nothing errored.
