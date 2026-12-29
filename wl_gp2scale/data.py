"""
data.py  (wl_gp2scale)
======================
Load the 200k OMol25 subset and build the descriptor-independent regression
target, plus the per-molecule ``data_id`` category used for block-sparsity.

Target (identical construction to the validation pipeline, reimplemented here so
this module is self-contained):

    y_i = E_total(i) - m(x_i)
    m(x) = intercept + sum_Z n_Z eps_Z + [charge, |charge|, charge^2, spin, n_atoms^2]

``m`` is a ridge-fit extensive (element-referencing) mean; the GP regresses the
intensive residual y. E_total is recoverable as ``y_pred + m(x)``.

Category. ``atoms.info["data_id"]`` labels the OMol25 subset a molecule came from
(proteins, electrolytes, metal complexes, organics, ...). We map the string ids
to contiguous integers so the kernel can skip cross-category blocks. Confirm the
exact key on your shards; override via ``category_key`` if it differs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np


# ----------------------------- extensive mean ------------------------------


def extra_feats(Z_list, charge: float, spin: float) -> np.ndarray:
    n = float(len(Z_list))
    return np.array([charge, abs(charge), charge**2, spin, n**2], dtype=float)


@dataclass
class ExtensiveMean:
    ridge: float = 1e-6
    elements_: np.ndarray = field(default=None, repr=False)
    index_: dict = field(default=None, repr=False)
    coef_: np.ndarray = field(default=None, repr=False)
    intercept_: float = 0.0

    def _design(self, Z_lists, charges, spins) -> np.ndarray:
        counts = np.zeros((len(Z_lists), len(self.elements_)))
        for i, Zs in enumerate(Z_lists):
            for Z in Zs:
                j = self.index_.get(int(Z))
                if j is not None:
                    counts[i, j] += 1.0
        extra = np.vstack(
            [extra_feats(Zs, c, s) for Zs, c, s in zip(Z_lists, charges, spins)]
        )
        return np.hstack([counts, extra])

    def fit(self, Z_lists, y_total, charges, spins) -> "ExtensiveMean":
        self.elements_ = np.array(sorted({int(z) for Zs in Z_lists for z in Zs}))
        self.index_ = {int(z): j for j, z in enumerate(self.elements_)}
        X = self._design(Z_lists, charges, spins)
        X = np.hstack([np.ones((len(X), 1)), X])
        R = self.ridge * np.eye(X.shape[1])
        R[0, 0] = 0.0
        beta = np.linalg.solve(X.T @ X + R, X.T @ np.asarray(y_total, float))
        self.intercept_, self.coef_ = float(beta[0]), beta[1:]
        return self

    def predict(self, Z_lists, charges, spins) -> np.ndarray:
        return self.intercept_ + self._design(Z_lists, charges, spins) @ self.coef_

    def residual(self, Z_lists, y_total, charges, spins) -> np.ndarray:
        return np.asarray(y_total, float) - self.predict(Z_lists, charges, spins)

    def save(self, path):
        np.savez(path, elements=self.elements_, coef=self.coef_,
                 intercept=self.intercept_)


# ----------------------------- subset + target -----------------------------


@dataclass
class Dataset:
    """One loaded split: molecules, target residual, and integer categories."""
    atoms: list
    y: np.ndarray                    # (N,) intensive residual
    data_id: np.ndarray             # (N,) integer category id
    category_names: list            # index -> original string id
    mean: ExtensiveMean

    def __len__(self):
        return len(self.atoms)


def _encode_categories(raw_ids):
    """Map arbitrary (string) data_id values to contiguous integers, sorted for
    reproducibility. Returns (int_array, names_list)."""
    names = sorted({str(r) for r in raw_ids})
    lut = {name: i for i, name in enumerate(names)}
    return np.array([lut[str(r)] for r in raw_ids], dtype=np.int64), names


def _load_materialized(path, idx_path, n):
    """Return a cached, fully-materialised Dataset (ONE sequential read) or None.

    A miss (no file), an unreadable/stale pickle, or a cache older than the frozen
    index file (indices were regenerated) all fall back to re-materialising, so the
    cache can never silently serve the wrong molecules."""
    if not os.path.exists(path):
        return None
    if os.path.exists(idx_path) and os.path.getmtime(idx_path) > os.path.getmtime(path):
        print(f"[data] materialised cache older than {idx_path}; re-materialising")
        return None
    import pickle

    try:
        with open(path, "rb") as f:
            d = pickle.load(f)
    except Exception as e:  # pragma: no cover - stale pickle across ASE versions etc.
        print(f"[data] materialised cache {path} unreadable ({e}); re-materialising")
        return None
    if not isinstance(d, Dataset) or len(d.atoms) != n:
        print(f"[data] materialised cache {path} stale (n mismatch); re-materialising")
        return None
    print(f"[data] loaded materialised cache {path} ({len(d.atoms):,} molecules) "
          f"-- skipped {n:,} random lmdb lookups")
    return d


def _save_materialized(path, dataset):
    """Pickle the whole Dataset to ONE file via an atomic write (temp + os.replace),
    so an interrupted run never leaves a half-written cache behind."""
    import pickle

    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        print(f"[data] wrote materialised cache {path} "
              f"({os.path.getsize(path) / 1e6:.0f} MB)")
    except Exception as e:  # pragma: no cover
        print(f"[data] could not write materialised cache ({e})")
        if os.path.exists(tmp):
            os.remove(tmp)


#: cluster sample drawn by ``data_exploration.geom_sample`` -- whole (formula, charge,
#: spin) groups taken intact. See ``sampling="cluster"`` in ``get_data``.
CLUSTER_SAMPLE = os.path.join("data_exploration", "cache", "geom_clusters_200017.npz")


def cluster_indices(n, path=CLUSTER_SAMPLE, seed=0):
    """Global dataset indices from the CLUSTER sample, keeping drawn groups intact.

    WHY A CLUSTER SAMPLE AND NOT A UNIFORM DRAW. Training the support radius on a uniform
    subset measures the wrong geometry. A uniform 200k of 4M keeps 5% of the points, so
    every neighbourhood is thinned by 20x and the k-th nearest neighbour sits ~20^(1/d)
    further out than it does in the full dataset. The radius that yields 200 neighbours in
    the subsample is therefore NOT the radius that yields 200 in the target, and worse,
    any genuine sparsity is invisible: the subsample is sparse because we made it sparse.
    Whatever the chain learns would have to be un-learned at 4M.

    Drawing whole groups keeps local density at its full-dataset value inside each group,
    which is where the kernel's support actually lives. ``data_exploration.geom_sample``
    already draws exactly this -- every member of each sampled (formula, charge, spin)
    group, 200,017 structures -- for a different purpose (the molecular-graph ceiling
    needs within-group pairs, which a uniform draw also destroys). Same requirement, same
    sample.

    Groups are kept WHOLE when trimming to ``n``: taking a random n rows out of the file
    would re-introduce exactly the thinning the sample exists to avoid, just at 200k
    instead of 4M. Groups are dropped, never split.

    The group key is NOT stored in the sample file. ``row`` there is the census row index
    -- one per structure, all 200,017 distinct -- so using it as the key would silently
    make every structure its own group of size 1, and the "whole groups" trimming would
    degenerate into exactly the uniform draw this function exists to avoid. It fails
    silently and looks correct, so the key is recomputed from the census the same way
    ``geom_sample`` drew it: ``mix(formula, mix(charge, spin))``.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"cluster sample not found at {path}. Build it with:\n"
            f"    python -m data_exploration.geom_sample --sample clusters "
            f"--n 200000 --workers 8")
    d = np.load(path, allow_pickle=True)
    gidx = np.asarray(d["gidx"], dtype=np.int64)
    if n >= len(gidx):
        print(f"[data] cluster sample has {len(gidx):,} rows <= requested n={n:,}; "
              f"using all of them")
        return np.sort(gidx)

    from data_exploration.census import load_census
    from data_exploration.families import mix
    row = np.asarray(d["row"], dtype=np.int64)
    c, _names, _counts, _fam = load_census(columns=["formula", "charge", "spin"])
    key_all = mix(c["formula"], mix(c["charge"].astype(np.uint64),
                                    c["spin"].astype(np.uint64)))
    grp = key_all[row]
    keys, inv = np.unique(grp, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(keys))
    sizes = np.bincount(inv, minlength=len(keys))
    take, tot = [], 0
    for g in order:
        if tot + sizes[g] > n:
            continue                       # drop the group, never split it
        take.append(g)
        tot += sizes[g]
        if tot == n:
            break
    keep = np.isin(inv, np.array(take, dtype=np.int64))
    out = np.sort(gidx[keep])
    print(f"[data] cluster subset: {len(out):,} rows from {len(take):,} whole groups "
          f"(of {len(keys):,} available); groups kept intact, never split")
    return out


def get_data(
    src: str = "train_4M",
    n: int = 200_000,
    seed: int = 0,
    charge_key: str = "lowdin_charges",
    category_key: str = "data_id",
    cache_dir: str = "cache",
    sampling: str = "uniform",
) -> Dataset:
    """Draw (or reuse a frozen) n-molecule subset with valid charges, build the
    residual target, and extract integer categories. Indices are frozen to
    ``cache_dir/subset_indices_{n}.npy`` so featurizer/reducer see identical rows.

    ``sampling="cluster"`` sources the subset from ``cluster_indices`` instead of a
    uniform draw, which is what the radius training needs -- see that function. The two
    sampling modes get SEPARATE cache files: they are different datasets at the same n,
    and sharing ``subset_indices_{n}.npy`` between them would silently hand one run the
    other's rows.
    """
    if sampling not in ("uniform", "cluster"):
        raise ValueError("sampling must be 'uniform' or 'cluster'")
    os.makedirs(cache_dir, exist_ok=True)
    suf = "" if sampling == "uniform" else "_cluster"
    idx_path = os.path.join(cache_dir, f"subset_indices_{n}{suf}.npy")
    mat_path = os.path.join(cache_dir, f"materialized_{n}{suf}.pkl")

    # FAST PATH: a materialised cache turns n RANDOM lmdb lookups (latency-bound on a
    # network filesystem -- what stalls runs even when bulk throughput is fine) into
    # ONE sequential read. On a hit we skip opening the dataset entirely.
    cached = _load_materialized(mat_path, idx_path, n)
    if cached is not None:
        return cached

    from fairchem.core.datasets import AseDBDataset

    ds = AseDBDataset({"src": src})
    N = len(ds)
    print(f"[data] source has {N:,} structures; requesting n={n:,}")

    if os.path.exists(idx_path):
        idxs = np.load(idx_path)
        print(f"[data] reusing cached {sampling} subset of {len(idxs):,} indices")
    elif sampling == "cluster":
        idxs = cluster_indices(n, seed=seed)
        # The charge filter the uniform path applies row by row is applied here too, but
        # AFTER group selection: dropping individual rows for a missing charge would split
        # groups, so a group that loses members is simply smaller, not re-drawn. Report the
        # loss rather than hiding it -- it changes the realised n.
        keep = []
        for k, i in enumerate(idxs):
            q = ds.get_atoms(int(i)).info.get(charge_key)
            if q is not None and not np.any(np.isnan(np.asarray(q, float))):
                keep.append(int(i))
            if (k + 1) % 50_000 == 0:
                print(f"[data]   charge-checked {k + 1:,}/{len(idxs):,}")
        dropped = len(idxs) - len(keep)
        idxs = np.array(keep)
        print(f"[data] cluster subset: {len(idxs):,} rows kept, {dropped:,} dropped for "
              f"missing/NaN {charge_key}")
        np.save(idx_path, idxs)
    else:
        rng = np.random.default_rng(seed)
        pool = rng.permutation(N)
        idxs, p = [], 0
        while len(idxs) < n and p < N:
            i = int(pool[p]); p += 1
            q = ds.get_atoms(i).info.get(charge_key)
            if q is not None and not np.any(np.isnan(np.asarray(q, float))):
                idxs.append(i)
            if p % 50_000 == 0:
                print(f"[data]   scanned {p:,}, kept {len(idxs):,}")
        idxs = np.array(idxs)
        if len(idxs) < n:
            raise RuntimeError(f"only {len(idxs)} valid molecules found (< {n})")
        np.save(idx_path, idxs)
        print(f"[data] drew and froze {len(idxs):,} indices (scanned {p:,})")

    atoms, Z, Y, C, S, raw_cat = [], [], [], [], [], []
    for k, i in enumerate(idxs):
        a = ds.get_atoms(int(i))
        atoms.append(a)
        Z.append(a.get_atomic_numbers().tolist())
        Y.append(float(a.get_potential_energy()))
        C.append(float(a.info.get("charge", 0)))
        S.append(float(a.info.get("spin", 1)))
        raw_cat.append(a.info.get(category_key, "unknown"))
        if (k + 1) % 25_000 == 0:
            print(f"[data]   materialised {k + 1:,}/{len(idxs):,} molecules")

    mean = ExtensiveMean().fit(Z, Y, C, S)
    y = mean.residual(Z, Y, C, S)
    cats, names = _encode_categories(raw_cat)
    # `suf` here for the same reason it is on the index and materialisation caches: the
    # cluster and uniform subsets are DIFFERENT datasets at the same n, with different
    # ExtensiveMean fits and different residuals. Sharing these filenames meant a cluster
    # run silently overwrote the uniform run's mean model and residual -- caught only
    # because git flagged two modified files after a smoke test.
    mean.save(os.path.join(cache_dir, f"mean_model_{n}{suf}.npz"))
    np.save(os.path.join(cache_dir, f"y_residual_{n}{suf}.npy"), y)
    print(
        f"[data] residual var={np.var(y):.4g} (std {np.std(y):.4g}); "
        f"{len(names)} categories: {names}"
    )
    dataset = Dataset(atoms=atoms, y=y, data_id=cats, category_names=names, mean=mean)
    _save_materialized(mat_path, dataset)   # pay the random-access cost ONCE
    return dataset


def stratified_sample_indices(data_id: np.ndarray, size: int, seed: int = 0) -> np.ndarray:
    """Indices of a representative sample covering EVERY category (min 1 each), and
    actually reaching ``size`` when the data allows.

    Categories smaller than ``size // n_categories`` would otherwise leave the sample
    short (e.g. 11,228 instead of 20,000 across 10 OMol25 categories), which inflates
    the WL out-of-vocabulary rate. So we top up from the remainder after the
    per-category pass. If ``size >= len(data_id)`` every index is returned."""
    data_id = np.asarray(data_id)
    n = len(data_id)
    if size >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    cats = np.unique(data_id)
    per = max(1, size // len(cats))
    picks = []
    for c in cats:
        idx = np.where(data_id == c)[0]
        picks.append(rng.choice(idx, size=min(len(idx), per), replace=False))
    out = np.concatenate(picks)
    if len(out) < size:
        rest = np.setdiff1d(np.arange(n), out)
        extra = rng.choice(rest, size=min(len(rest), size - len(out)), replace=False)
        out = np.concatenate([out, extra])
    elif len(out) > size:
        out = rng.choice(out, size=size, replace=False)
    return np.sort(out)
