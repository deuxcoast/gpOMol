"""Sweep the sparsity prior's strength and report the whole tradeoff curve.

WHY A SWEEP RATHER THAN A CHOSEN STRENGTH. The likelihood on this data wants a DENSE
covariance -- every informative family's radius optimum sits at 81-100% block density,
worth +58 to +1344 nats per family (`percat-radius-and-likelihood-gate`). So whatever
sparsity the trained model has comes from the prior, and the prior's strength is then not
a nuisance parameter: it is the single number that decides the answer. Reporting one
strength invites the obvious question of what the others gave, and the honest form of the
result is the curve.

It is also the position paper's sec 7 question made quantitative. That section says a
dense learned radius means gp2Scale "offers no computational advantage over a standard
dense GP". This sweep measures the exchange rate directly: how much accuracy and CRPS does
the model give up per decade of prior strength, and where -- if anywhere -- there is a
strength that buys real sparsity for little loss.

WHAT EACH POINT COSTS. One full MCMC chain, plus one predict pass to score it. That is
hours at 200k, so the sweep is written to be RESUMABLE: each strength writes its own
output file and is skipped if present, so the job can be requeued and will pick up where
it stopped rather than repeating chains that already ran.

    python scripts/prior_sweep.py --n 20000 --strengths 1 10 100 1000 --n-updates 200
    sbatch submit_prior_sweep.sh                      # at 200k, on Perlmutter
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from score_calibration import crps_gaussian, coverage, split_scale  # noqa: E402

STRENGTHS = (1.0, 10.0, 100.0, 1000.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strengths", type=float, nargs="+", default=list(STRENGTHS),
                    help="gamma strengths, in NATS charged to double the radius. Read "
                         "them against the likelihood's appetite: +58 to +1344 nats per "
                         "family for widening toward dense. A strength well below that "
                         "range will simply lose, which is itself a reportable result.")
    ap.add_argument("--prior-neighbors", type=int, default=200,
                    help="where the gamma's MODE sits, in neighbours per row. Held fixed "
                         "across the sweep: the sweep varies how hard the prior pulls, "
                         "not where it pulls to, or the curve would confound the two.")
    ap.add_argument("--n-updates", type=int, default=400)
    ap.add_argument("--sampling", default="cluster", choices=["cluster", "uniform"])
    ap.add_argument("--nte", type=int, default=800)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scheduler-file", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="cache/prior_sweep")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split

    from wl_gp2scale.data import get_data
    from wl_gp2scale.pipeline import (build_channels, build_gp, connect_dask, predict,
                                      release_gp, sort_by_category, with_category_tag)
    from wl_gp2scale.reduce import LinearEmbeddingMean
    from wl_gp2scale.train_mcmc import RadiusTrainConfig, report, train_radii

    client = connect_dask(a.scheduler_file, a.workers)
    ds = get_data(src="train_4M", n=a.n, seed=0, sampling=a.sampling)
    idx = np.arange(len(ds.atoms))
    tr, te = train_test_split(idx, test_size=0.2, random_state=a.seed)
    names = ["wl", "geom"]
    cfg0 = RadiusTrainConfig(n=a.n, seed=a.seed, sampling=a.sampling,
                             n_updates=a.n_updates, device=a.device,
                             prior_neighbors=a.prior_neighbors)

    # ONE featurisation for the whole sweep. Every strength must see byte-identical
    # embeddings or the curve mixes prior strength with featurisation noise, and the
    # differences here are the entire result.
    chan = build_channels(
        [ds.atoms[i] for i in tr], ds.y[tr], ds.data_id[tr],
        [ds.atoms[i] for i in te], ds.data_id[te],
        set(names) | set(cfg0.mean_channels), client=client,
        pls=cfg0.pls, depth=cfg0.depth, min_count=cfg0.min_count,
        bond_mult=cfg0.bond_mult, geom_top_k=cfg0.geom_top_k,
        target_neighbors=cfg0.seed_neighbors, diag_sample=cfg0.diag_sample)
    size_tr = np.array([len(ds.atoms[i]) for i in tr], float)
    size_te = np.array([len(ds.atoms[i]) for i in te], float)

    Zm_tr = np.hstack([chan[c]["Ztr"] for c in cfg0.mean_channels])
    Zm_te = np.hstack([chan[c]["Zte"] for c in cfg0.mean_channels])
    mean = LinearEmbeddingMean().fit(Zm_tr, ds.y[tr], size=size_tr)
    r_te = ds.y[te] - mean.predict(Zm_te, size=size_te)
    sel = np.random.default_rng(0).choice(len(te), min(a.nte, len(te)), replace=False)

    rows = []
    for s in a.strengths:
        out = os.path.join(a.out, f"prior_{a.n}_s{a.seed}_nats{s:g}.npz")
        if os.path.exists(out):
            print(f"[sweep] {out} exists, skipping (the sweep is resumable on purpose)")
            rows.append(dict(np.load(out, allow_pickle=True)))
            continue
        print("\n" + "#" * 96)
        print(f"# PRIOR STRENGTH {s:g} nats per doubling   "
              f"(mode at the {a.prior_neighbors}-neighbour radius)")
        print("#" * 96, flush=True)
        cfg = RadiusTrainConfig(**{**vars(cfg0), "prior_nats_per_doubling": s,
                                   "checkpoint": out.replace(".npz", "_chk.npz")})
        t0 = time.time()
        res = train_radii(chan, ds.y[tr], ds.data_id[tr], client, cfg,
                          names=names, size_tr=size_tr)
        report(res, names, cfg, chan=chan, cat_tr=ds.data_id[tr])

        # score the MAP hyperparameters held out, so the curve carries the metric the
        # paper reports rather than only the likelihood the prior is fighting
        C = len(names)
        specs, off = [], 0
        for i, nm in enumerate(names):
            d = chan[nm]["Ztr"].shape[1]
            specs.append((off, off + d, float(res.hps_map[C + i])))
            off += d
        Ztr = np.hstack([chan[c]["Ztr"] for c in names])
        Zte = np.hstack([chan[c]["Zte"] for c in names])
        r_tr = ds.y[tr] - mean.predict(Zm_tr, size=size_tr)
        Xtr, ys, _ = sort_by_category(with_category_tag(Ztr, ds.data_id[tr]), r_tr)
        gp, _ = build_gp(Xtr, ys, None, None, client, channels=specs,
                         signal_var=res.hps_map[:C], jitter=cfg.jitter,
                         batch_size=cfg.batch_size, compute_device="cpu",
                         device=cfg.device, linalg_mode=cfg.linalg,
                         solve_maxiter=cfg.solve_maxiter, solve_tol=cfg.solve_tol)
        Xte = with_category_tag(Zte, ds.data_id[te])
        m_gp, v_gp = predict(gp, Xte[sel], batch=100, variance=True, verbose=True)
        del gp
        release_gp(client)

        err = r_te[sel] - m_gp
        sd = np.sqrt(np.maximum(v_gp, 0.0) + cfg.jitter)
        mse = float(np.mean(err ** 2))
        flat = np.full(len(err), np.sqrt(mse))
        al, h2 = split_scale(err, sd)
        af, _ = split_scale(err, flat)
        skill_sf = 100.0 * (1.0 - np.mean(crps_gaussian(r_te[sel][h2], m_gp[h2],
                                                        al * sd[h2]))
                            / np.mean(crps_gaussian(r_te[sel][h2], m_gp[h2],
                                                    af * flat[h2])))
        rec = dict(nats=s, r_map=res.hps_map[C:], sv_map=res.hps_map[:C],
                   at_bound=np.array([str(res.at_bound[f"r_{n}"]) for n in names]),
                   r2=float(r2_score(r_te[sel], m_gp)), rmse=float(np.sqrt(mse)),
                   crps=float(np.mean(crps_gaussian(r_te[sel], m_gp, sd))),
                   crps_flat=float(np.mean(crps_gaussian(r_te[sel], m_gp, flat))),
                   skill_sf=float(skill_sf), cov95=coverage(err, sd, 0.95),
                   stdz=float(np.std(err / sd)),
                   sd_range=float(np.percentile(sd, 90) / np.percentile(sd, 10)),
                   sec=time.time() - t0, n=a.n, seed=a.seed,
                   prior_neighbors=a.prior_neighbors, names=np.array(names))
        np.savez(out, **rec)
        rows.append(rec)
        print(f"[sweep] strength {s:g}: R2 {rec['r2']:+.4f}  scale-free skill "
              f"{rec['skill_sf']:+.2f}%  cov95 {rec['cov95']:.3f}  "
              f"r*={np.round(rec['r_map'], 4)}  ({rec['sec'] / 60:.1f}m) -> {out}",
              flush=True)

    print("\n" + "=" * 96)
    print("THE TRADEOFF CURVE")
    print("=" * 96)
    print(f"{'nats/doubling':>14} {'r_wl':>9} {'r_geom':>9} {'at bound':>12} {'R2':>9} "
          f"{'skill':>9} {'cov95':>7} {'std(z)':>7} {'sd-range':>9}")
    for r in rows:
        ab = ",".join(x for x in np.atleast_1d(r["at_bound"]) if x not in ("None", ""))
        print(f"{float(r['nats']):>14g} {float(r['r_map'][0]):>9.4f} "
              f"{float(r['r_map'][1]):>9.4f} {(ab or '-'):>12} {float(r['r2']):>+9.4f} "
              f"{float(r['skill_sf']):>+8.2f}% {float(r['cov95']):>7.3f} "
              f"{float(r['stdz']):>7.3f} {float(r['sd_range']):>9.2f}")
    print()
    print("  READ THE 'at bound' COLUMN FIRST. A radius pinned to a bound was chosen by")
    print("  the box, not by the prior-likelihood contest, so that row measures the box.")
    print("  Expect it at the weak end, where the likelihood pulls toward dense until the")
    print("  memory budget stops it -- and that is the position paper's sec 7 outcome,")
    print("  stated as a measurement rather than an assertion.")
    print("  Then read R2 and skill against the radius: if they are flat while the radius")
    print("  falls by a large factor, sparsity is nearly free here and the budget should")
    print("  be set by the 4M memory constraint. If they fall with it, the sparsity is")
    print("  being paid for, and the paper should say what it costs.")


if __name__ == "__main__":
    main()
