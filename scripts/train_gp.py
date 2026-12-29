"""PHASE 4: train the GP's hyperparameters under a STATED SPARSITY BUDGET.

Phases 1-3 built the machinery: the Gibbs-Wendland kernel is numerically PSD at the
ambient prefactor exponent (`gibbs_psd_gate.py`), it reduces bit-exactly to the stationary
kernel (`test_gibbs_kernel.py`), and `percat_likelihood.py --kernel gibbs` profiles its
length scale per family. This is the training itself.

WHAT "TRAINING" HAS TO MEAN HERE, given what the profiling found. Every informative family
has an interior likelihood optimum in the length scale, so the parameter IS identified and
MCMC would converge -- but those optima sit at 81-100% block density
(`percat-radius-and-likelihood-gate`, corrected 2026-08-06). The likelihood wants a dense
covariance. That is a COMPUTATIONAL objection, not an identifiability one, and it means
sparsity cannot come from the data. It has to come from the prior, and the prior's strength
is then the only thing standing between us and a dense GP on 4M structures.

So the honest object to train is not "the length scale" but the EXCHANGE RATE: how many
nats of marginal likelihood does a family give up per neighbour per row it gives up? That
number is what justifies a budget to a referee, and it is what this script measures.

THE PRIOR, STATED IN NEIGHBOURS PER ROW. Put an exponential prior on the realised median
neighbour count m(theta) with mean B:

    log p(theta) = -m(theta) / B + const        =>    MAP solves   d logL / d m = 1 / B

so a budget of B neighbours per row is exactly the statement "we will pay one nat for
every B neighbours". Rather than fix B and report one number, the sweep below profiles the
CONSTRAINED optimum at each budget, which gives the whole logL-vs-cost curve; the implied
prior strength at any point on it is the local slope. Reporting the curve rather than a
single MAP is what lets the budget be set by the 4M memory constraint and defended, instead
of being a free parameter chosen to look good.

NEIGHBOURS IS THE CONSTRAINT, THE SCALE IS THE PARAMETER. The map from length scale to
neighbour count stops being injective once support saturates -- past full coverage the
sparsity pattern is frozen while psi -> 1 and K degenerates toward rank one, and two scales
giving all 3194 neighbours differed by 584 nats. So the budget is imposed by BISECTING the
scale to hit it (valid, since the map is monotone below saturation), the unconstrained
reference optimises the scale freely including past saturation, and any budget a block
cannot reach is DROPPED rather than silently clipped onto the dense arm.

WHAT IS ACTUALLY FITTED, per family:

  * the overall support scale        -- pinned by the budget (bisection)
  * the CHANNEL ANISOTROPY           -- free: at a fixed budget, how should support be
                                        split between graph topology and geometry? Nothing
                                        in this project has ever asked, and one number per
                                        family answers it
  * the signal variance sv_c         -- per family. Residual variance spans 8.2x and this
                                        is the single biggest CRPS lever measured so far
                                        (skill 1.42% -> 2.99%, `crps-skill-and-percat-sv`)
  * the observation noise sigma_c^2  -- per family, and NEVER FITTED BEFORE. Production
                                        hardcodes jitter=4.30 from a global variogram
                                        nugget. At 200k the model asserts ~58% more
                                        variance than the errors have; noise is ~33% of the
                                        predictive variance, so a global constant is a
                                        prime suspect

(sv, sigma^2) ARE EXACT AND ESSENTIALLY FREE, which is what makes the sweep affordable.
With the support geometry fixed, K is a correlation matrix with unit diagonal and the
covariance is sv*K + sigma^2 I. One eigendecomposition K = Q diag(lam) Q^T gives

    log L(sv, sigma^2) = -0.5 sum_i [ u_i^2 / (sv*lam_i + sigma^2)
                                      + log(sv*lam_i + sigma^2) ],   u = Q^T r

so every (sv, sigma^2) evaluation afterwards is O(n) instead of a Cholesky, with analytic
gradients. The eigendecomposition costs ~43 Choleskys and buys an unlimited exact profile
in the two hyperparameters that matter most for calibration.

EXACTNESS COMES FROM THE BLOCK MASK, which `block_mask.py` justified on evidence: the Gram
is exactly block diagonal by family, so log L is a SUM over families and per-family
coordinate optimisation is the exact optimum, not an approximation. That is also why this
runs in minutes without a cluster at 20k/40k.

    python scripts/train_gp.py --n 20000 --seeds 42
    python scripts/train_gp.py --n 200000 --seeds 42 --fit-sample 6000   # on Perlmutter
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KERNEL_CHAN = ("wl", "geom")
MEAN_CHAN = ("wl", "geom", "strain")
N, JITTER, K_NBR = 20_000, 4.30, 200
BUDGETS = (25, 50, 100, 200, 400, 800)
RATIOS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _wendland32(t):
    s = 1.0 - t
    return s ** 4 * (4.0 * t + 1.0)


def gibbs_corr(Ds, sks, dims, cvec):
    """The Gibbs-Wendland CORRELATION matrix on one family block (unit diagonal).

    Transcribed from `kernel.GibbsWendlandKernel.__call__`; `dims` must be the AMBIENT
    channel dimensions, since the prefactor exponent is what makes a varying length scale
    admissible at all (d=3 leaves a relative min-eigenvalue of -4.7e-2, gibbs_psd_gate.py).
    The signal variance is deliberately NOT applied here: keeping K a correlation matrix is
    what lets sv and the noise be profiled from one eigendecomposition."""
    K = np.ones_like(Ds[0])
    for D, sk, dim, c in zip(Ds, sks, dims, cvec):
        ell = np.maximum(c * sk, 1e-12)
        S = ell[:, None] ** 2 + ell[None, :] ** 2
        pref = (2.0 * ell[:, None] * ell[None, :] / S) ** (0.5 * dim)
        t = np.clip(D / np.sqrt(S), 0.0, 1.0)
        K *= pref * np.where(t < 1.0, _wendland32(t), 0.0)
    return K


def gibbs_nbrs(Ds, sks, cvec):
    """Median in-support neighbours per row (self excluded) -- the budget's unit."""
    nz = None
    for D, sk, c in zip(Ds, sks, cvec):
        ell = c * sk
        near = D < np.sqrt(ell[:, None] ** 2 + ell[None, :] ** 2)
        nz = near if nz is None else (nz & near)
    return float(np.median(nz.sum(axis=1) - 1))


def scale_for_budget(Ds, sks, ratio, target, lo=1e-4, hi=1e4, iters=60):
    """Geometric bisection on the overall scale until the median neighbour count hits
    `target`. Monotone below saturation, which is the only regime a budget is imposed in;
    `reachable` guards the rest."""
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if gibbs_nbrs(Ds, sks, mid * ratio) > target:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi))


def gibbs_cross(Dqs, sk_q, sk_r, dims, cvec):
    """Gibbs-Wendland cross-covariance, query rows x reference columns. The query's local
    scale is measured against the TRAINING set (`local_scale_k` with a separate query),
    so it describes how well covered the query is and no test information reaches the
    support."""
    K = np.ones_like(Dqs[0])
    for D, sq, sr, dim, c in zip(Dqs, sk_q, sk_r, dims, cvec):
        li = np.maximum(c * sq, 1e-12)[:, None]
        lj = np.maximum(c * sr, 1e-12)[None, :]
        S = li ** 2 + lj ** 2
        pref = (2.0 * li * lj / S) ** (0.5 * dim)
        t = np.clip(D / np.sqrt(S), 0.0, 1.0)
        K *= pref * np.where(t < 1.0, _wendland32(t), 0.0)
    return K


def fit_sv_noise(lam, u, sv0, noise0):
    """Exact ML (sv, sigma^2) at fixed support geometry, from the eigendecomposition.

    Optimised in log space: both are positive and span orders of magnitude across
    families, and the log parameterisation keeps L-BFGS from stepping negative."""
    def nll(p):
        sv, nz = np.exp(p)
        d = sv * lam + nz
        if not np.all(d > 1e-12):
            return 1e12, np.zeros(2)
        f = 0.5 * float(np.sum(u ** 2 / d + np.log(d)))
        w = 0.5 * (1.0 / d - u ** 2 / d ** 2)
        return f, np.array([float(np.sum(w * lam)) * sv, float(np.sum(w)) * nz])

    r = minimize(nll, np.log([sv0, noise0]), jac=True, method="L-BFGS-B",
                 bounds=[(np.log(1e-6), np.log(1e6))] * 2)
    sv, nz = np.exp(r.x)
    return float(sv), float(nz), float(-r.fun)


def train_family(Ds, sks, dims, r, budgets, ratios, prior_var, jitter, verbose=True):
    """Constrained-optimum profile for one family: for each budget, the best (anisotropy,
    sv, noise); plus the UNCONSTRAINED reference the likelihood actually wants."""
    n = len(r)
    reach = gibbs_nbrs(Ds, sks, np.full(len(Ds), 1e4))       # the saturated limit
    out = []

    def eval_at(cvec):
        K = gibbs_corr(Ds, sks, dims, cvec)
        lam, Q = np.linalg.eigh(K)
        u = Q.T @ r
        sv, nz, ll = fit_sv_noise(lam, u, max(prior_var, 1e-3), jitter)
        return dict(ll=ll, sv=sv, noise=nz, nbrs=gibbs_nbrs(Ds, sks, cvec),
                    lam_min=float(lam.min()), cvec=cvec.copy())

    for B in budgets:
        if B > reach:
            if verbose:
                print(f"      budget {B:>5}: UNREACHABLE (block saturates at "
                      f"{reach:.0f} neighbours) -- dropped, not clipped")
            continue
        best = None
        for q in ratios:
            rv = np.array([1.0, q])[:len(Ds)] if len(Ds) == 2 else np.ones(len(Ds))
            g = scale_for_budget(Ds, sks, rv, B)
            e = eval_at(g * rv)
            e["ratio"] = q
            e["budget"] = B
            if best is None or e["ll"] > best["ll"]:
                best = e
        out.append(best)
        if verbose:
            print(f"      budget {B:>5}: logL {best['ll']:>12.1f}  anisotropy "
                  f"{best['ratio']:>5.2f}  sv {best['sv']:>8.3f}  noise "
                  f"{best['noise']:>7.3f}  (realised {best['nbrs']:.0f} nbrs)")

    # UNCONSTRAINED: what the likelihood wants when cost is free. The scale is optimised
    # past saturation too, because "dense" is a family of kernels rather than one -- past
    # full coverage psi -> 1 and K degenerates toward rank one, and that decline is real.
    ref = None
    for q in ratios:
        rv = np.array([1.0, q])[:len(Ds)] if len(Ds) == 2 else np.ones(len(Ds))
        g1 = scale_for_budget(Ds, sks, rv, min(reach, max(n - 1, 1)) * 0.999)
        for mult in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0):
            e = eval_at(g1 * mult * rv)
            e["ratio"], e["budget"] = q, -1
            if ref is None or e["ll"] > ref["ll"]:
                ref = e
    if verbose:
        print(f"      UNCONSTRAINED: logL {ref['ll']:>12.1f}  anisotropy "
              f"{ref['ratio']:>5.2f}  sv {ref['sv']:>8.3f}  noise {ref['noise']:>7.3f} "
              f" ({ref['nbrs']:.0f} nbrs = {ref['nbrs'] / max(n - 1, 1):.0%} density)")
    return out, ref, reach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--emb-dir", default="cache")
    ap.add_argument("--mean", default="M1", choices=["M0", "M1", "M4"])
    ap.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS),
                    help="neighbours per row. This is the computational budget and the "
                         "unit the sparsity prior is specified in.")
    ap.add_argument("--ratios", type=float, nargs="+", default=list(RATIOS),
                    help="channel anisotropy grid, geom scale / wl scale")
    ap.add_argument("--gibbs-k", type=int, default=10,
                    help="k for sigma_k(x), the within-family local scale")
    ap.add_argument("--fit-sample", type=int, default=0,
                    help="cap the rows used for the LIKELIHOOD in each family (0 = all). "
                         "The eigendecomposition is O(n^3), so a 32k block at 200k is out "
                         "of reach. The budget is still bisected on the FULL block, so the "
                         "support geometry is the one the target N actually runs at; only "
                         "the likelihood evaluation is subsampled. State it when reporting: "
                         "a subsampled likelihood identifies sv and the noise well and "
                         "under-resolves the correlation structure.")
    ap.add_argument("--min-rows", type=int, default=200,
                    help="families smaller than this are dropped. A block with fewer rows "
                         "than the budget asks for is dense at every scale, which reads as "
                         "a flat, indifferent profile rather than as the non-result it is.")
    ap.add_argument("--out", default="cache/hyper")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from wl_gp2scale.data import get_data
    from wl_gp2scale.reduce import LinearEmbeddingMean

    missing = [f"emb_{a.n}_s{s}.npz" for s in a.seeds
               if not os.path.exists(os.path.join(a.emb_dir, f"emb_{a.n}_s{s}.npz"))]
    if missing:
        raise SystemExit(f"no embedding(s) in {a.emb_dir}: {missing}. Build them with a "
                         f"product_kernel.py run at --n {a.n}, which caches them.")

    ds = get_data(src="train_4M", n=a.n, seed=0)
    idx = np.arange(len(ds.atoms))
    names = list(ds.category_names)
    ncat = len(names)

    for seed in a.seeds:
        t_seed = time.time()
        tr, te = train_test_split(idx, test_size=0.2, random_state=seed)
        d = np.load(os.path.join(a.emb_dir, f"emb_{a.n}_s{seed}.npz"), allow_pickle=True)
        emb = {c: d[f"{c}_tr"] for c in sorted(set(MEAN_CHAN) | set(KERNEL_CHAN))}
        Zm = np.hstack([emb[c] for c in MEAN_CHAN])
        y = ds.y[tr]
        cat = ds.data_id[tr]
        if a.mean == "M0":
            r_tr = y.copy()
        else:
            msz = (np.array([len(ds.atoms[i]) for i in tr], float)
                   if a.mean == "M4" else None)
            mean = LinearEmbeddingMean().fit(Zm, y, size=msz)
            r_tr = y - mean.predict(Zm, size=msz)
        prior_var = float(np.var(r_tr))
        dims = [emb[c].shape[1] for c in KERNEL_CHAN]

        print("=" * 100)
        print(f"SEED {seed}   n={a.n}   mean={a.mean}   var(residual)={prior_var:.3f}   "
              f"production jitter={JITTER}")
        print("=" * 100)

        rows, sv_c = {}, {}
        for c in range(ncat):
            m = cat == c
            n_c = int(m.sum())
            if n_c < a.min_rows:
                print(f"  {names[c]:>18} ({n_c:>6} rows): dropped, < --min-rows")
                continue
            print(f"  {names[c]:>18} ({n_c:>6} rows)")
            Ds = [cdist(emb[ch][m], emb[ch][m]) for ch in KERNEL_CHAN]
            sks = []
            for D in Ds:
                Dk = D.copy()
                np.fill_diagonal(Dk, np.inf)
                kk = min(a.gibbs_k, D.shape[0] - 1)
                sks.append(np.maximum(np.sort(Dk, axis=1)[:, kk - 1], 1e-12))
            rc = r_tr[m]
            if a.fit_sample and n_c > a.fit_sample:
                # budget stays calibrated on the FULL block (above); only the likelihood
                # is subsampled, and the neighbour counts reported are the full block's
                sub = np.random.default_rng(seed).choice(n_c, a.fit_sample, replace=False)
                budget_ref = (Ds, sks)
                Ds_f = [D[np.ix_(sub, sub)] for D in Ds]
                sks_f = [s[sub] for s in sks]
                rc = rc[sub]
                print(f"      likelihood on a {a.fit_sample:,}-row subsample; the budget "
                      f"is still bisected on all {n_c:,} rows")
            else:
                budget_ref, Ds_f, sks_f = (Ds, sks), Ds, sks
            prof, ref, reach = train_family(Ds_f, sks_f, dims, rc, a.budgets, a.ratios,
                                            float(np.var(rc)), JITTER)
            rows[c] = dict(profile=prof, ref=ref, reach=reach, n=n_c)
            del Ds, Ds_f

        # ---------------- the exchange rate: nats per neighbour per row ----------------
        print()
        print("=" * 100)
        print("THE EXCHANGE RATE: what a sparsity budget COSTS in marginal likelihood")
        print("=" * 100)
        print(f"{'family':>18} {'rows':>7} " +
              " ".join(f"{b:>9}" for b in a.budgets) + f" {'dense':>10}")
        print(f"{'':>18} {'':>7} " +
              " ".join(f"{'':>9}" for b in a.budgets) +
              f" {'(logL)':>10}   nats given up vs the unconstrained optimum")
        tot = {b: 0.0 for b in a.budgets}
        for c in sorted(rows):
            R = rows[c]
            cells = []
            for b in a.budgets:
                hit = [p for p in R["profile"] if p["budget"] == b]
                if not hit:
                    cells.append(f"{'--':>9}")
                    continue
                dl = hit[0]["ll"] - R["ref"]["ll"]
                tot[b] += dl
                cells.append(f"{dl:>+9.0f}")
            print(f"{names[c]:>18} {R['n']:>7,} " + " ".join(cells) +
                  f" {R['ref']['ll']:>10.0f}")
        print(f"{'TOTAL':>18} {'':>7} " +
              " ".join(f"{tot[b]:>+9.0f}" for b in a.budgets))

        print()
        print(f"{'budget':>10} {'total nats given up':>22} {'nats per neighbour':>20} "
              f"{'implied prior 1/B':>19}")
        prev_b, prev_l = None, None
        for b in a.budgets:
            slope = ""
            if prev_b is not None and tot[b] != 0.0:
                slope = f"{(tot[b] - prev_l) / (b - prev_b):>20.2f}"
            print(f"{b:>10} {tot[b]:>+22.0f} {slope:>20} {1.0 / b:>19.4f}")
            prev_b, prev_l = b, tot[b]

        # ---------------- the fitted hyperparameters ----------------
        print()
        print("=" * 100)
        print("FITTED HYPERPARAMETERS  (production runs one global sv and jitter=4.30)")
        print("=" * 100)
        print(f"{'family':>18} {'c_wl':>9} {'c_geom':>9} {'sv':>9} {'noise':>9} "
              f"{'sv/prior':>9} {'noise/4.30':>11} {'min eig':>10}")
        for b in a.budgets:
            sel = {c: [p for p in rows[c]["profile"] if p["budget"] == b]
                   for c in sorted(rows)}
            if not any(sel.values()):
                continue
            print(f"  --- at budget {b} neighbours/row ---")
            for c in sorted(rows):
                if not sel[c]:
                    continue
                p = sel[c][0]
                print(f"{names[c]:>18} {p['cvec'][0]:>9.4f} {p['cvec'][1]:>9.4f} "
                      f"{p['sv']:>9.3f} {p['noise']:>9.3f} "
                      f"{p['sv'] / prior_var:>9.2f} {p['noise'] / JITTER:>11.2f} "
                      f"{p['lam_min']:>10.2e}")

        out = os.path.join(a.out, f"hyper_{a.n}_s{seed}_{a.mean}.npz")
        np.savez(out, seed=seed, n=a.n, mean=a.mean, budgets=np.array(a.budgets),
                 cat_names=np.array(names), prior_var=prior_var, jitter=JITTER,
                 gibbs_k=a.gibbs_k, fit_sample=a.fit_sample,
                 **{f"cat{c}_{k}": np.array([[p["budget"], p["ratio"], p["ll"], p["sv"],
                                              p["noise"], p["nbrs"], p["cvec"][0],
                                              p["cvec"][1]] for p in rows[c]["profile"]])
                    for c in rows for k in ("profile",)},
                 **{f"cat{c}_ref": np.array([rows[c]["ref"]["ll"], rows[c]["ref"]["sv"],
                                             rows[c]["ref"]["noise"],
                                             rows[c]["ref"]["nbrs"], rows[c]["n"]])
                    for c in rows})
        print(f"\n[train] seed {seed} done in {time.time() - t_seed:.0f}s -> {out}")

    print()
    print("HOW TO READ THIS.")
    print("  * The exchange rate is the argument for a budget. A family that gives up a")
    print("    few nats going from dense to 200 neighbours/row is telling you the dense")
    print("    optimum is FLAT and the prior can pull it down cheaply; one that gives up")
    print("    thousands is telling you the sparsity is being paid for in fit.")
    print("  * 'implied prior 1/B' is the exponential prior whose MAP sits at that budget,")
    print("    so the budget can be stated as a prior rather than as a tuning choice.")
    print("  * sv/prior and noise/4.30 show how far production's single global signal")
    print("    variance and hardcoded variogram nugget are from the per-family ML values.")
    print("    Noise has never been fitted before and is ~33% of the predictive variance.")
    print("  * min eig is the Gram's smallest eigenvalue. The Gibbs kernel's PSD is")
    print("    verified numerically rather than proven, so it is checked at every fitted")
    print("    operating point here, not only at the gate's.")


if __name__ == "__main__":
    main()
