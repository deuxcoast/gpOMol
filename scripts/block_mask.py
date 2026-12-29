"""Is the cross-family block mask justified?

`kernel.py` zeroes cross-category covariance unconditionally. That is not a tweak: a
block-diagonal covariance FACTORISES, so the model is mathematically identical to ten
independent per-family GPs and a point in family c has a posterior depending on family c's
data alone. "An exact GP on 4M structures" is currently ten exact GPs on ~400k each. A
referee will notice, so the mask has to be defended on evidence or dropped.

WHY THE EVIDENCE WE HAVE DOES NOT SETTLE IT. Everything assembled so far is about
DESCRIPTOR GEOMETRY -- families overlap at 1.22x separation, k-NN distances are unimodal,
~30% of cross-family pairs are closer than the typical within-family pair
(`sparsity-not-discovered`). Every one of those is a statement about where points sit. The
mask is a statement about COVARIANCE: it asserts that two molecules from different
families have zero residual covariance NO MATTER HOW CLOSE they are in the descriptor.
Those are different claims, and the second has never been measured. Close-but-uncorrelated
is exactly the configuration in which heavy overlap and a correct mask coexist.

STAGE 1 (`--stage variogram`) MEASURES THE COVARIANCE DIRECTLY, and it is cheap.
Empirical semivariogram of the GP's own residual, computed SEPARATELY on within-family and
cross-family pairs, binned by the same support coordinate the kernel uses:

    t = max_c d_c / rho_c        (t < 1 <=> the product kernel gives this pair support)

If the cross-family covariance at t < 1 tracks the within-family covariance, then
cross-family pairs at the same descriptor distance carry the same information, the mask is
deleting it, and it should go. If the cross-family covariance is ~0 while the within-family
one is not, then proximity means something DIFFERENT across families than within one, and
zeroing it is right despite the overlap -- a chemistry statement the geometry diagnostics
could not see either way.

THE STATISTIC IS A BINNED CORRELATION, NOT A SEMIVARIOGRAM, and that choice is
load-bearing. gamma(h) = 0.5 E[(z_i - z_j)^2] only equals `sill - covariance` if the sill
is a constant, and on this residual it is not: gamma climbs monotonically to 3.4-3.9x its
nominal sill and never plateaus, because pairs far apart in the descriptor are pairs of
INTRINSICALLY high-variance points (`sparsity-not-discovered`, and RADIUS_CALIBRATION's
refusal to read a range off it). Normalising by a far-bin "sill" would therefore divide by
a selection effect. The pair correlation

    corr(bin) = E[z_i z_j] / sqrt( E[z_i^2] E[z_j^2] ),   all three moments over the SAME
                                                          pairs in the SAME bin

normalises each bin by its own endpoints' magnitudes, so endpoint selection cancels
exactly and what is left is covariance. It is also the quantity the kernel literally
asserts, which is the one the mask sets to zero.

TWO CONFOUNDS, BOTH CONTROLLED, because either one alone would fake the favourable answer:

  * FAMILY OFFSETS. `LinearEmbeddingMean` (M1) has no per-family intercept, so each
    family's residual carries its own mean. A shared offset correlates every within-family
    pair and no cross-family pair, which would produce the "mask is right" picture out of a
    mean-model deficiency rather than a covariance structure -- and the fix for that is one
    intercept, not a block-diagonal Gram.
  * VARIANCE SPREAD. Residual variance spans 8.2x across families, so a cross pair's sill
    is 0.5(v_a + v_b) while a within pair's is v_c. Comparing raw gammas would compare
    different sills.

`--center none` shows the raw effect, `--center family` removes the offset, and
`--center standardize` (the default, and the one to believe) removes both by working with
z_i = (r_i - mean_c) / sd_c, whose sill is 1 for both pair types by construction.

STAGE 2 (`--stage gp`) is the end-to-end arm: the same dense exact GP with and without the
mask, DENSITY-MATCHED, scored on R^2, CRPS skill and coverage. Dropping the mask adds
in-support pairs and so raises the realised density, and density alone moves both R^2 and
sigma*'s ranking (RADIUS_CALIBRATION.md) -- so the maskless arm's radius is shrunk until
its density equals the masked arm's. At equal cost, the question is whether support is
better spent within families or wherever the geometry puts it.

Dense on purpose: at this size the exact Cholesky removes the sparse solver as a source of
difference between the arms, which is not what is being tested.
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from score_calibration import crps_gaussian, coverage, split_scale  # noqa: E402

N, JITTER, K_NBR = 20_000, 4.30, 200
KERNEL_CHAN = ("wl", "geom")
MEAN_CHAN = ("wl", "geom", "strain")


def wendland(t):
    s = np.clip(1.0 - t, 0.0, None)
    return np.where(t < 1.0, s ** 4 * (4.0 * t + 1.0), 0.0)


def load_seed(seed, n, emb_dir, mean_rung="M1"):
    """Everything downstream needs: embeddings, residual, categories."""
    from wl_gp2scale.data import get_data
    from wl_gp2scale.reduce import LinearEmbeddingMean

    d = np.load(os.path.join(emb_dir, f"emb_{n}_s{seed}.npz"), allow_pickle=True)
    ds = get_data(src="train_4M", n=n, seed=0)
    idx = np.arange(len(ds.atoms))
    tr, te = train_test_split(idx, test_size=0.2, random_state=seed)
    emb = {c: {"Ztr": d[f"{c}_tr"], "Zte": d[f"{c}_te"]} for c in
           sorted(set(MEAN_CHAN) | set(KERNEL_CHAN))}
    Zm_tr = np.hstack([emb[c]["Ztr"] for c in MEAN_CHAN])
    Zm_te = np.hstack([emb[c]["Zte"] for c in MEAN_CHAN])
    size_tr = np.array([len(ds.atoms[i]) for i in tr], float)
    size_te = np.array([len(ds.atoms[i]) for i in te], float)
    msz = size_tr if mean_rung == "M4" else None
    tsz = size_te if mean_rung == "M4" else None
    mean = LinearEmbeddingMean().fit(Zm_tr, ds.y[tr], size=msz)
    r_tr = ds.y[tr] - mean.predict(Zm_tr, size=msz)
    r_te = ds.y[te] - mean.predict(Zm_te, size=tsz)
    return dict(ds=ds, tr=tr, te=te, emb=emb, r_tr=r_tr, r_te=r_te,
                cat_tr=ds.data_id[tr], cat_te=ds.data_id[te],
                names=list(ds.category_names), ncat=len(ds.category_names))


def base_radii(S, chans, target=K_NBR, sample=5000):
    """The production per-channel radii: the 200-same-category-neighbour heuristic."""
    from wl_gp2scale.cutoff import cutoff_for_neighbors
    return np.array([
        cutoff_for_neighbors(S["emb"][c]["Ztr"], S["emb"][c]["Zte"], target,
                             dim=S["emb"][c]["Ztr"].shape[1],
                             data_id_tr=S["cat_tr"], data_id_te=S["cat_te"],
                             sample=sample)
        for c in chans])


def match_product_scale(bands, cat_row, cat_tr, base, target_density):
    """One common multiplier on both channel radii until the MASKED intersection support
    hits `target_density`. Reproduces product_kernel.py's matching so this script's
    operating point is the one production actually runs at."""
    def dens(s):
        nz = None
        for D, c in zip(bands, base * s):
            near = D < c
            nz = near if nz is None else (nz & near)
        nz &= cat_row[:, None] == cat_tr[None, :]
        return float(nz.mean())
    lo, hi = 1.0, 8.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if dens(mid) > target_density:
            hi = mid
        else:
            lo = mid
    s = 0.5 * (lo + hi)
    return s, dens(s)


# ---------------------------------------------------------------------------
# STAGE 1: the paired semivariogram
# ---------------------------------------------------------------------------

def stage_variogram(S, a, seed):
    chans = list(KERNEL_CHAN)
    Ztr = [S["emb"][c]["Ztr"] for c in chans]
    cat, r = S["cat_tr"], S["r_tr"]
    n = len(r)

    rng = np.random.default_rng(0)
    ridx = rng.choice(n, size=min(a.sample, n), replace=False)

    base = base_radii(S, chans, sample=a.diag_sample)
    bands = [cdist(Z[ridx], Z) for Z in Ztr]
    # the density the additive baseline runs at (UNION support, masked) -- the target
    nz = None
    for D, c in zip(bands, base):
        near = D < c
        nz = near if nz is None else (nz | near)
    nz &= cat[ridx][:, None] == cat[None, :]
    d_add = float(nz.mean())
    s, d_p = match_product_scale(bands, cat[ridx], cat, base, d_add)
    rho = base * s
    print(f"[vgram] seed {seed}: base radii {np.round(base, 3).tolist()}, product matched "
          f"at x{s:.3f} -> rho {np.round(rho, 3).tolist()} "
          f"(density {d_p:.3e} vs additive target {d_add:.3e})")

    # the support coordinate the kernel actually uses: t < 1 <=> in support
    t = np.max(np.stack([D / c for D, c in zip(bands, rho)]), axis=0)
    del bands
    same = cat[ridx][:, None] == cat[None, :]
    self_pair = ridx[:, None] == np.arange(n)[None, :]

    # z: the residual, centred/standardised per family as requested
    z = r.astype(float).copy()
    if a.center in ("family", "standardize"):
        for c in np.unique(cat):
            m = cat == c
            z[m] -= z[m].mean()
    if a.center == "standardize":
        for c in np.unique(cat):
            m = cat == c
            sd = z[m].std()
            if sd > 0:
                z[m] /= sd
    zr, zc = z[ridx][:, None], z[None, :]
    P = zr * zc                                  # pair product moment
    Ai, Aj = zr ** 2 * np.ones_like(zc), np.ones_like(zr) * zc ** 2

    def corr(mask):
        """Pearson correlation over the selected PAIRS, normalised by those same pairs'
        endpoint second moments -- so selecting on t cannot manufacture a trend."""
        k = int(mask.sum())
        if k == 0:
            return np.nan, 0
        num = float(P[mask].mean())
        den = np.sqrt(float(Ai[mask].mean()) * float(Aj[mask].mean()))
        return (num / den if den > 0 else np.nan), k

    edges = np.array(a.bins, float)
    print(f"\n{'t band':>14} {'within: corr':>13} {'n pairs':>12} "
          f"{'cross: corr':>13} {'n pairs':>12} {'cross-within':>13}")
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inb = (t >= lo) & (t < hi) & ~self_pair
        cw, nw = corr(inb & same)
        cx, nx = corr(inb & ~same)
        rows.append((lo, hi, cw, nw, cx, nx))
        print(f"{lo:>6.2f}-{hi:<7.2f} {cw:>+13.4f} {nw:>12,} "
              f"{cx:>+13.4f} {nx:>12,} {cx - cw:>+13.4f}")

    far = (t >= edges[-1]) & ~self_pair
    c_far_w, _ = corr(far & same)
    c_far_x, _ = corr(far & ~same)
    ins = (t < 1.0) & ~self_pair
    cw_in, n_w = corr(ins & same)
    cx_in, n_x = corr(ins & ~same)
    frac_cross = n_x / max(n_w + n_x, 1)

    print(f"\n  far pairs (t >= {edges[-1]:g}), the no-covariance reference:  "
          f"within {c_far_w:+.4f}   cross {c_far_x:+.4f}")
    print(f"  IN SUPPORT (t < 1):   within {cw_in:+.4f} ({n_w:,} pairs)   "
          f"cross {cx_in:+.4f} ({n_x:,} pairs)")
    print(f"  of the pairs the kernel WOULD support without the mask, {frac_cross:.1%} "
          f"are cross-family -- that is the share the mask deletes")
    return dict(seed=seed, center=a.center, rows=np.array(rows), c_far_w=c_far_w,
                c_far_x=c_far_x, cw_in=cw_in, cx_in=cx_in, frac_cross=frac_cross,
                rho=rho, scale=s, dens=d_p)


# ---------------------------------------------------------------------------
# STAGE 2: the end-to-end arm -- masked vs maskless, density-matched
# ---------------------------------------------------------------------------

def _support(Ds, rho, cat_row, cat_col, mask):
    """Intersection (product-kernel) support indicator, optionally category-masked."""
    nz = None
    for D, c in zip(Ds, rho):
        near = D < c
        nz = near if nz is None else (nz & near)
    if mask:
        nz = nz & (cat_row[:, None] == cat_col[None, :])
    return nz


def _bisect_density(Ds, base, cat_row, cat_col, mask, target, lo=0.05, hi=8.0, it=40):
    def dens(s):
        return float(_support(Ds, base * s, cat_row, cat_col, mask).mean())
    for _ in range(it):
        mid = np.sqrt(lo * hi)
        if dens(mid) > target:
            hi = mid
        else:
            lo = mid
    s = np.sqrt(lo * hi)
    return s, dens(s)


def _gp_arm(Dtr, Dte, base, s, cat_tr, cat_te, r_tr, sv, mask, jitter=JITTER):
    """Dense exact GP with the product (intersection) Wendland at radii base*s.

    Dense on purpose: the sparse CG solver is not what is being compared, and at this
    size an exact Cholesky removes it as a source of difference between the arms."""
    rho = base * s
    Kt = np.ones((Dtr[0].shape[0],) * 2)
    Ks = np.ones(Dte[0].shape)
    for D, Dq, c in zip(Dtr, Dte, rho):
        Kt *= wendland(D / c)
        Ks *= wendland(Dq / c)
    if mask:
        Kt *= (cat_tr[:, None] == cat_tr[None, :])
        Ks *= (cat_te[:, None] == cat_tr[None, :])
    Kt *= sv
    Ks *= sv
    Kt[np.diag_indices_from(Kt)] += jitter
    L = np.linalg.cholesky(Kt)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, r_tr))
    mu = Ks @ alpha
    V = np.linalg.solve(L, Ks.T)
    var = np.maximum(sv - np.einsum("ij,ij->j", V, V), 0.0)
    return mu, var


def _score(r_te, mu, var, jitter=JITTER):
    err = r_te - mu
    sd = np.sqrt(var + jitter)
    mse = float(np.mean(err ** 2))
    flat = np.full(len(err), np.sqrt(mse))
    c_gp = float(np.mean(crps_gaussian(r_te, mu, sd)))
    c_fl = float(np.mean(crps_gaussian(r_te, mu, flat)))
    al, h2 = split_scale(err, sd)
    af, _ = split_scale(err, flat)
    cs = float(np.mean(crps_gaussian(r_te[h2], mu[h2], al * sd[h2])))
    cf = float(np.mean(crps_gaussian(r_te[h2], mu[h2], af * flat[h2])))
    return dict(r2=float(r2_score(r_te, mu)), rmse=float(np.sqrt(mse)),
                crps=c_gp, skill=100.0 * (c_fl - c_gp) / c_fl,
                skill_sf=100.0 * (cf - cs) / cf,
                cov95=coverage(err, sd, 0.95), stdz=float(np.std(err / sd)),
                rng=float(np.percentile(sd, 90) / np.percentile(sd, 10)))


def stage_gp(S, a, seed):
    chans = list(KERNEL_CHAN)
    rng = np.random.default_rng(seed)
    tr_i = rng.choice(len(S["r_tr"]), min(a.ntr, len(S["r_tr"])), replace=False)
    te_i = rng.choice(len(S["r_te"]), min(a.nte, len(S["r_te"])), replace=False)
    Ztr = [S["emb"][c]["Ztr"][tr_i] for c in chans]
    Zte = [S["emb"][c]["Zte"][te_i] for c in chans]
    cat_tr, cat_te = S["cat_tr"][tr_i], S["cat_te"][te_i]
    r_tr, r_te = S["r_tr"][tr_i], S["r_te"][te_i]

    if a.family_intercept:
        # THE CONTROL STAGE 1 DEMANDS. M1 has no per-family intercept, so each family's
        # residual carries its own mean -- which correlates every within-family pair and
        # no cross-family pair, for a reason that is a mean-model deficiency rather than
        # a covariance structure. Fitting the intercept on TRAIN only and applying it to
        # test keeps it honest. If the mask's advantage lives here, one intercept buys it
        # and a block-diagonal Gram is not needed.
        for c in np.unique(cat_tr):
            m = cat_tr == c
            b = float(r_tr[m].mean())
            r_tr[m] -= b
            r_te[cat_te == c] -= b

    Dtr = [cdist(Z, Z) for Z in Ztr]
    Dte = [cdist(Zq, Z) for Zq, Z in zip(Zte, Ztr)]
    sv = float(np.var(r_tr))

    # the operating point, rebuilt on THIS subsample so the neighbour-count policy is the
    # one the arms actually run at rather than one imported from a different n
    base = np.array([float(np.median(np.partition(D, min(K_NBR, D.shape[1] - 1),
                                                  axis=1)[:, min(K_NBR, D.shape[1] - 1)]))
                     for D in Dtr])
    nz = None
    for D, c in zip(Dtr, base):
        near = D < c
        nz = near if nz is None else (nz | near)
    d_target = float((nz & (cat_tr[:, None] == cat_tr[None, :])).mean())
    s_m, d_m = _bisect_density(Dtr, base, cat_tr, cat_tr, True, d_target)
    s_u, d_u = _bisect_density(Dtr, base, cat_tr, cat_tr, False, d_target)
    d_wide = float(_support(Dtr, base * s_m, cat_tr, cat_tr, False).mean())
    print(f"[gp] seed {seed}: {len(tr_i):,} train / {len(te_i):,} test, sv={sv:.3f}"
          + ("  [per-family intercept removed]" if a.family_intercept else ""))
    print(f"[gp] seed {seed}: masked x{s_m:.3f} -> density {d_m:.4e}; maskless matched "
          f"x{s_u:.3f} -> {d_u:.4e}; maskless at the MASKED radius -> {d_wide:.4e} "
          f"({d_wide / max(d_m, 1e-12):.2f}x the cost)")

    arms = [("masked (production)", s_m, True),
            ("maskless, density-matched", s_u, False),
            ("maskless, same radius", s_m, False)]
    res = []
    n_tr_by_cat = np.bincount(cat_tr, minlength=int(cat_tr.max()) + 1)
    for name, s, mask in arms:
        t0 = time.time()
        mu, var = _gp_arm(Dtr, Dte, base, s, cat_tr, cat_te, r_tr, sv, mask)
        m = _score(r_te, mu, var)
        # kept per point so the verdict can break the comparison down BY FAMILY SIZE.
        # The aggregate hides the question that matters most: cross-family borrowing
        # should help a 200-row family far more than a 3,000-row one, so a mask that
        # wins on average may still be the wrong call for the small blocks.
        m.update(arm=name, seed=seed, scale=s, mask=mask,
                 dens=float(_support(Dtr, base * s, cat_tr, cat_tr, mask).mean()),
                 cat=cat_te, err=r_te - mu, sd=np.sqrt(var + JITTER), y=r_te,
                 n_tr_by_cat=n_tr_by_cat)
        res.append(m)
        print(f"   {name:>26}  R2 {m['r2']:>+7.4f}  skill {m['skill']:>+6.2f}%  "
              f"scale-free {m['skill_sf']:>+6.2f}%  cov95 {m['cov95']:.3f}  "
              f"std(z) {m['stdz']:.3f}  sd-range {m['rng']:.2f}  ({time.time() - t0:.0f}s)")
    return res


def _fam_skill(arm, m):
    """Scale-free CRPS skill on one family's test points, same construction as _score:
    each candidate gets its own global sigma scale on half the points and is scored on
    the other, so this measures the SHAPE of sigma rather than its scale."""
    err, sd, y = arm["err"][m], arm["sd"][m], arm["y"][m]
    mu = y - err
    mse = float(np.mean(err ** 2))
    flat = np.full(len(err), np.sqrt(mse))
    al, h2 = split_scale(err, sd)
    af, _ = split_scale(err, flat)
    cs = float(np.mean(crps_gaussian(y[h2], mu[h2], al * sd[h2])))
    cf = float(np.mean(crps_gaussian(y[h2], mu[h2], af * flat[h2])))
    return 100.0 * (cf - cs) / cf


def verdict_gp(res, a):
    """Paired within seed: the arms share a split, a mean, a subsample and a density, so
    the per-seed DIFFERENCE is the estimate and its spread is the error bar. Comparing
    arm means across seeds would be dominated by seed-to-seed variation the pairing
    removes -- 20k is unstable enough for that to matter (WL std 0.076 across seeds)."""
    names = [x["arm"] for x in res[:3]]
    seeds = sorted({x["seed"] for x in res})
    print("=" * 96)
    print("VERDICT" + ("  [per-family intercept removed]" if a.family_intercept else ""))
    print("=" * 96)
    print(f"{'arm':>26} {'density':>10} {'R2':>9} {'skill':>8} {'scale-free':>11} "
          f"{'cov95':>7} {'std(z)':>7} {'sd-range':>9}")
    by = {n: [x for x in res if x["arm"] == n] for n in names}
    for n in names:
        g = lambda k: float(np.mean([x[k] for x in by[n]]))
        print(f"{n:>26} {g('dens'):>10.3e} {g('r2'):>+9.4f} {g('skill'):>+7.2f}% "
              f"{g('skill_sf'):>+10.2f}% {g('cov95'):>7.3f} {g('stdz'):>7.3f} "
              f"{g('rng'):>9.2f}")
    print(f"\n  PAIRED differences vs the masked arm, over {len(seeds)} seed(s):")
    print(f"{'arm':>26} {'d R2':>16} {'d skill':>18} {'d scale-free':>20}")
    base = {x["seed"]: x for x in by[names[0]]}
    for n in names[1:]:
        d = {k: np.array([x[k] - base[x["seed"]][k] for x in by[n]])
             for k in ("r2", "skill", "skill_sf")}
        f = lambda k: (f"{d[k].mean():+.4f} +- "
                       f"{d[k].std(ddof=1) / np.sqrt(len(seeds)):.4f}"
                       if len(seeds) > 1 else f"{d[k].mean():+.4f}")
        print(f"{n:>26} {f('r2'):>16} {f('skill'):>18} {f('skill_sf'):>20}")
    # ---- BY FAMILY SIZE: does the mask cost the small blocks? ----
    names_c = a._cat_names
    print()
    print("=" * 96)
    print("BY FAMILY SIZE  (maskless density-matched MINUS masked, paired within seed)")
    print("=" * 96)
    print("  A small family has few same-family neighbours to borrow from, so it is the")
    print("  one cross-family covariance should rescue. If the mask's win is carried by")
    print("  the big blocks while the small ones lose, the right design is a mask with")
    print("  exceptions, not a mask.")
    print(f"\n{'family':>18} {'n_train':>8} {'n_test':>7} {'MSE change':>12} "
          f"{'d CRPS skill':>13} {'seeds agree':>12}")
    base_by = {(x['seed']): x for x in by[names[0]]}
    alt_by = {(x['seed']): x for x in by[names[1]]}
    cats = sorted(set(np.concatenate([x["cat"] for x in by[names[0]]]).tolist()))
    for c in cats:
        dm, dsk, ntr, nte = [], [], [], []
        for sd_ in seeds:
            b, al = base_by[sd_], alt_by[sd_]
            m = b["cat"] == c
            if m.sum() < 25:
                continue
            mse_b = float(np.mean(b["err"][m] ** 2))
            mse_a = float(np.mean(al["err"][m] ** 2))
            dm.append((mse_a - mse_b) / max(mse_b, 1e-12))
            dsk.append(_fam_skill(al, m) - _fam_skill(b, m))
            ntr.append(int(b["n_tr_by_cat"][c]))
            nte.append(int(m.sum()))
        if not dm:
            continue
        dm, dsk = np.array(dm), np.array(dsk)
        agree = "yes" if np.all(dm > 0) or np.all(dm < 0) else "NO"
        print(f"{str(names_c[c]):>18} {int(np.mean(ntr)):>8,} {int(np.mean(nte)):>7,} "
              f"{100 * dm.mean():>+11.1f}% {dsk.mean():>+13.2f} {agree:>12}")
    print("\n  MSE change is the maskless arm's MSE relative to the masked arm's, on that")
    print("  family's test points. POSITIVE means dropping the mask made that family")
    print("  WORSE, i.e. the mask is helping it. Families with <25 test points in a seed")
    print("  are skipped for that seed rather than reported as noise.")

    print()
    print("  The DENSITY-MATCHED row is the comparison: it asks whether, at equal")
    print("  computational cost, support is better spent within families or wherever the")
    print("  descriptor puts it. The same-radius row is the unmatched version -- it buys")
    print("  whatever it buys by paying more, and the cost multiple is printed above.")
    print("  Re-run with --family-intercept before concluding. Stage 1 shows more than")
    print("  half the mask's apparent justification is M1's missing per-family intercept")
    print("  plus the 8.2x spread in per-family residual variance, and neither of those")
    print("  is an argument for a block-diagonal Gram.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="variogram", choices=["variogram", "gp"])
    ap.add_argument("--ntr", type=int, default=8000,
                    help="train rows for the dense exact solve (stage gp)")
    ap.add_argument("--nte", type=int, default=2000)
    ap.add_argument("--family-intercept", action="store_true",
                    help="remove a per-family intercept from the residual first, fitted "
                         "on train only. Stage 1 shows the offset accounts for a large "
                         "part of the mask's apparent justification, so this separates "
                         "'the mask encodes chemistry' from 'the mean model is missing "
                         "ten numbers'.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--emb-dir", default="cache")
    ap.add_argument("--mean", default="M1", choices=["M0", "M1", "M4"])
    ap.add_argument("--sample", type=int, default=4000,
                    help="rows in the pair sample; each is a (sample x n_train) block")
    ap.add_argument("--diag-sample", type=int, default=5000,
                    help="must match production's, or the radii are not production's")
    ap.add_argument("--center", default="standardize",
                    choices=["none", "family", "standardize"],
                    help="'none' shows the raw effect, which CONFOUNDS the covariance "
                         "question with M1's missing per-family intercept and with the "
                         "8.2x spread in per-family residual variance. 'standardize' "
                         "removes both and is the arm to believe.")
    ap.add_argument("--bins", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0])
    a = ap.parse_args()

    out = []
    for seed in a.seeds:
        t0 = time.time()
        S = load_seed(seed, a.n, a.emb_dir, a.mean)
        print("=" * 96)
        print(f"SEED {seed}   n={a.n}  mean={a.mean}"
              + (f"  centring={a.center}" if a.stage == "variogram" else ""))
        print("=" * 96)
        if a.stage == "gp":
            a._cat_names = S["names"]
            out.extend(stage_gp(S, a, seed))
        else:
            out.append(stage_variogram(S, a, seed))
        print(f"  ({time.time() - t0:.0f}s)\n")

    if a.stage == "gp":
        return verdict_gp(out, a)

    print("=" * 96)
    print("VERDICT")
    print("=" * 96)
    cw = np.array([o["cw_in"] for o in out])
    cx = np.array([o["cx_in"] for o in out])
    fw = np.array([o["c_far_w"] for o in out])
    fx = np.array([o["c_far_x"] for o in out])
    print(f"  in-support (t < 1) residual correlation, mean over {len(out)} seed(s):")
    print(f"      within-family  {cw.mean():+.4f}  (per seed {np.round(cw, 4).tolist()})")
    print(f"      cross-family   {cx.mean():+.4f}  (per seed {np.round(cx, 4).tolist()})")
    print(f"      ratio cross/within {cx.mean() / cw.mean():.3f}")
    print(f"  far-pair reference:  within {fw.mean():+.4f}   cross {fx.mean():+.4f}")
    print(f"  cross-family share of the would-be support: "
          f"{np.mean([o['frac_cross'] for o in out]):.1%}")
    print()
    print("  READ IT THIS WAY. The mask asserts the cross-family number is ZERO. If it is")
    print("  in fact close to the within-family number, the mask is deleting covariance")
    print("  that exists and the block-diagonal design is throwing information away. If")
    print("  it is near zero while the within-family number is not, then closeness in the")
    print("  descriptor means something different across families than within one, and")
    print("  the mask is correct despite the 1.22x overlap -- which the geometry")
    print("  diagnostics could not have told us either way.")
    print("  Check --center none against --center standardize before concluding: under")
    print("  'none' a low cross-family correlation may be nothing but M1's missing")
    print("  per-family intercept, and that is fixed with an intercept, not a mask.")


if __name__ == "__main__":
    main()
