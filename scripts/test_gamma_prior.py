"""Regression tests for the sparsity-preferring prior in `train_mcmc`.

The prior is the only thing standing between this chain and a dense GP -- profiling put
every informative family's radius optimum at 81-100% block density -- so its two claims
have to be checked rather than assumed: that its mode sits exactly at the advertised
neighbour budget, and that it actually PENALISES wider radii by a stated number of nats.
A prior that is subtly flat would not error; it would quietly return the dense answer.

    python scripts/test_gamma_prior.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wl_gp2scale.train_mcmc import gamma_logpdf, shape_for_penalty  # noqa: E402


def test_mode_is_where_advertised():
    """argmax of the gamma is the mode it was parameterised by, to grid resolution."""
    for shape in (1.5, 2.0, 3.0, 8.0):
        for mode in (0.05, 0.39, 1.56, 12.0):
            r = np.linspace(1e-4, 8.0 * mode, 200_001)
            ll = np.array([gamma_logpdf([x], shape, [mode]) for x in r[::200]])
            hit = r[::200][int(np.argmax(ll))]
            assert abs(hit - mode) <= 1.1 * (r[200] - r[0]) * 1.0 + 0.02 * mode, (
                shape, mode, hit)


def test_penalises_wider_radii():
    """Sparsity-preferring means MONOTONE DECREASING above the mode. If this ever passed
    vacuously the chain would drift dense with no complaint from the prior."""
    for shape in (1.5, 3.0, 8.0, 100.0):
        mode = 0.39
        r = mode * np.array([1.0, 1.5, 2.0, 4.0, 8.0])
        ll = np.array([gamma_logpdf([x], shape, [mode]) for x in r])
        assert np.all(np.diff(ll) < 0), (shape, ll)


def test_strength_is_what_it_says_on_the_tin():
    """`shape_for_penalty(N)` must actually cost N nats to double the radius.

    This is the test that matters. The penalty is (k-1)(ln u - u + 1), so the shapes that
    look reasonable are useless here: k=3 charges 0.6 nats against a likelihood measured
    wanting HUNDREDS per family. A prior specified by shape would look configured and
    behave flat, and the failure mode is silent -- the chain simply returns the dense GP."""
    for nats in (1.0, 10.0, 200.0, 1000.0):
        k = shape_for_penalty(nats)
        for mode in (0.39, 1.56):
            got = gamma_logpdf([mode], k, [mode]) - gamma_logpdf([2 * mode], k, [mode])
            assert abs(got - nats) < 1e-6 * max(nats, 1.0), (nats, mode, got)
    # and the headline number from the docstring, so it cannot rot
    assert abs((gamma_logpdf([1.0], 3.0, [1.0]) - gamma_logpdf([2.0], 3.0, [1.0]))
               - 0.6137) < 1e-3


def test_rejects_flat_strength():
    """A zero or negative strength is a flat prior wearing a gamma's clothes."""
    for bad in (0.0, -5.0):
        try:
            shape_for_penalty(bad)
        except ValueError:
            continue
        raise AssertionError(f"strength {bad} was accepted")


def test_separable_across_channels():
    """The joint prior is a sum over channels, so a per-channel evaluation composes."""
    shape, mode = 3.0, np.array([0.39, 1.56])
    r = np.array([0.5, 2.0])
    joint = gamma_logpdf(r, shape, mode)
    parts = sum(gamma_logpdf([r[i]], shape, [mode[i]]) for i in range(2))
    assert abs(joint - parts) < 1e-12, (joint, parts)


def test_rejects_degenerate_shape():
    """k <= 1 puts the mode at 0, i.e. no budget at all -- must fail loudly, since a
    silently-exponential prior would look like a working sparsity prior in the config."""
    for bad in (0.5, 1.0):
        try:
            gamma_logpdf([0.39], bad, [0.39])
        except ValueError:
            continue
        raise AssertionError(f"shape {bad} was accepted")


def test_nonpositive_radius_is_impossible():
    """A zero radius gives D/0 -> nan inside the kernel; the prior must exclude it."""
    assert gamma_logpdf([0.0], 3.0, [0.39]) == -np.inf
    assert gamma_logpdf([-1.0], 3.0, [0.39]) == -np.inf


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"  ok  {f.__name__}")
    print(f"\n{len(fns)} passed")
    print("\nwhat the prior charges, in nats, relative to the budget radius:")
    print(f"{'strength (nats/doubling)':>26} {'shape k':>9} " +
          " ".join(f"{m:>8g}x" for m in (0.5, 1.0, 2.0, 4.0)))
    for nats in (0.6, 10.0, 200.0, 1000.0):
        k = shape_for_penalty(nats)
        row = " ".join(f"{gamma_logpdf([m], k, [1.0]) - gamma_logpdf([1.0], k, [1.0]):>+9.1f}"
                       for m in (0.5, 1.0, 2.0, 4.0))
        print(f"{nats:>26g} {k:>9.1f} {row}")
    print("\n  Weigh the rows against the likelihood: profiling measured per-family gains")
    print("  of +58 to +1344 nats for widening toward dense. A prior charging 0.6 nats a")
    print("  doubling -- the natural-looking shape k=3 -- is not in that contest at all.")
