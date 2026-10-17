"""Orakel (DEMO-PLAYBOOK §12): Kriterien gegen die Informationsform, Brute Force gegen direkte Auswertung, Greedy und Austausch gegen das Optimum, mittlerer Fehler gleich tr Gamma bei
Prior-Ziehungen, Auflösungsmatrix gegen SVD und Gaußkurve, Nullraum, Monotonie und Submodularität, Spiegelsymmetrie, Zwei-Spitzen-Prüfung. Jeder Test unter etwa 10 s."""

import itertools
import math

import numpy as np
import pytest

import vpl_evaluation as ev
import vpl_model as m
from inverse_generator import SplitMix64, grid, operator


def _world(n=48, w=0.03, noise=1e-2):
    a, s, p = ev.world(n, w)
    return a, s, p, ev.noise_sigma(n, w, noise)


def _info_cov(a, p, sigma, sites):
    """Posterior-Kovarianz in der Informationsform (P^-1 + A_S^T A_S / sigma²)^-1 (zweite Rechenroute)."""
    a_s = a[list(sites)]
    return np.linalg.inv(np.linalg.inv(p) + a_s.T @ a_s / sigma ** 2)


# ----------------------------------------------------------------------------- Kriterien und Brute Force

def test_criteria_match_the_information_form_for_random_designs():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    for seed in range(5):
        sites = m.random_sites(m.candidates(48), 3 + seed, seed)
        cov = _info_cov(a, p, sigma, sites)
        assert design.trace(sites) == pytest.approx(float(np.trace(cov)), rel=1e-6)
        assert design.logdet(sites) == pytest.approx(float(np.linalg.slogdet(cov)[1]), rel=1e-6)
        assert design.posterior(sites)[1] == pytest.approx(cov, rel=1e-5, abs=1e-8)


def test_brute_force_is_the_minimum_over_directly_evaluated_designs():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    cand = m.candidates(48)[:9]
    direct = {sub: (float(np.trace(_info_cov(a, p, sigma, sub))), float(np.linalg.slogdet(_info_cov(a, p, sigma, sub))[1])) for sub in itertools.combinations(cand, 3)}
    sites_a, value_a = m.brute_force(design, cand, 3, "A")
    sites_d, value_d = m.brute_force(design, cand, 3, "D")
    assert value_a == pytest.approx(min(v[0] for v in direct.values()), rel=1e-8) and value_d == pytest.approx(min(v[1] for v in direct.values()), rel=1e-8)
    assert direct[tuple(sites_a)][0] == pytest.approx(value_a, rel=1e-8) and direct[tuple(sites_d)][1] == pytest.approx(value_d, rel=1e-8)


def test_greedy_is_never_better_than_the_optimum_and_exchange_reaches_it():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    cand = m.candidates(48)
    for mm in (3, 4, 5):
        for crit in ("A", "D"):
            opt = m.brute_force(design, cand, mm, crit)[1]
            greedy_value = design.value(m.greedy(design, cand, mm, crit), crit)
            ex = m.exchange(design, cand, m.equispaced(cand, mm), crit)
            assert greedy_value >= opt - 1e-9 and ex[1] == pytest.approx(opt, rel=1e-9) and design.value(ex[0], crit) == pytest.approx(ex[1])
    gaps = [design.value(m.greedy(design, cand, mm, "A"), "A") / m.brute_force(design, cand, mm, "A")[1] - 1.0 for mm in (4, 5, 6)]
    assert min(gaps) > 0.03 and max(gaps) < 0.10                                                          # die Greedy-Lücke beim A-Kriterium


def test_equispaced_beats_greedy_for_six_sites_and_random_is_worse():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    cand = m.candidates(48)
    assert design.trace(m.equispaced(cand, 6)) < design.trace(m.greedy(design, cand, 6, "A"))
    rnd = np.mean([design.trace(m.random_sites(cand, 6, k)) for k in range(100)])
    assert rnd > 1.2 * m.brute_force(design, cand, 6, "A")[1]


# ----------------------------------------------------------------------------- Prior-Ziehungen und Phantom

def test_mean_squared_error_equals_trace_gamma_for_prior_draws():
    n = 48
    a, s, p, sigma = _world(n)
    design = m.Design(a, p, sigma)
    chol = np.linalg.cholesky(p)
    rng = SplitMix64(5)
    z = rng.normal(4000 * n).reshape(4000, n) @ chol.T
    eps = rng.normal(4000 * n).reshape(4000, n) * sigma
    for sites in (m.equispaced(m.candidates(n), 5), m.random_sites(m.candidates(n), 5, 3), [1, 4, 7, 10, 13]):
        gain, cov = design.posterior(sites)
        mse = float(np.mean(np.sum(((z @ a[sites].T + eps[:, sites]) @ gain.T - z) ** 2, axis=1)))
        assert mse == pytest.approx(design.trace(sites), rel=0.03)


def test_the_criterion_ranks_designs_for_prior_draws_but_not_for_the_phantom():
    res = ev.prior_phantom_experiment()
    assert res["spearman_prior_a"] > 0.7 and abs(res["spearman_phantom_a"]) < 0.2 and res["rank_a_prior"] < 100 and res["rank_a_phantom"] > 300
    assert res["best_err"] < 0.8 * res["a_opt_err"]


# ----------------------------------------------------------------------------- Auflösung und Nullraum

def test_tikhonov_resolution_is_the_svd_filter_and_bayes_with_a_white_prior_is_the_same_matrix():
    n, tau, sigma = 24, 0.5, 0.01
    a = operator(n, 0.03)
    lam = 0.05
    u, sv, vt = np.linalg.svd(a)
    r = m.tikhonov_resolution(a, lam)
    assert r == pytest.approx(vt.T @ np.diag(sv ** 2 / (sv ** 2 + lam ** 2)) @ vt, abs=1e-8) and np.trace(r) == pytest.approx(float(np.sum(sv ** 2 / (sv ** 2 + lam ** 2))))
    design = m.Design(a, tau ** 2 * np.eye(n), sigma)                                                    # Bayes mit weißem Prior: lambda = sigma / tau
    assert m.bayes_resolution(design, list(range(n))) == pytest.approx(m.tikhonov_resolution(a, sigma / tau), abs=1e-7)


def test_bayes_resolution_trace_is_the_variance_reduction_of_stueck_8():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    for sites in (list(range(48)), m.equispaced(m.candidates(48), 6), [5, 20, 33]):
        ev_ = np.linalg.eigvalsh(design.k[np.ix_(sites, sites)] / sigma ** 2)
        assert float(np.trace(m.bayes_resolution(design, sites))) == pytest.approx(float(np.sum(ev_ / (1.0 + ev_))), rel=1e-6)
    assert m.identified_directions(design, list(range(48))) == 30


def test_fwhm_of_a_gaussian_curve_of_known_width():
    x = np.arange(200, dtype=float)
    for width in (4.0, 10.0):
        col = np.exp(-((x - 100.0) ** 2) / (2.0 * width ** 2))
        assert m.fwhm(col) == pytest.approx(2.0 * math.sqrt(2.0 * math.log(2.0)) * width, rel=0.01)


def test_null_space_of_the_sites_stays_prior():
    n = 24
    a, s, p, sigma = _world(n)
    design = m.Design(a, p, sigma)
    sites = [3, 9, 15, 21]
    assert np.linalg.matrix_rank(a[sites]) == len(sites)
    null = np.linalg.svd(a[sites])[2][len(sites):]                                                       # Basis des Nullraums von A_S (n - m Vektoren)
    assert null.shape == (n - len(sites), n)
    gain, cov = design.posterior(sites)
    r = m.bayes_resolution(design, sites)
    for v in null[:5]:
        assert r @ v == pytest.approx(np.zeros(n), abs=1e-9)                                              # die Rekonstruktion sieht den Nullraum nicht
        assert cov @ (np.linalg.inv(p) @ v) == pytest.approx(v, abs=1e-6)                                 # dort bleibt der Posterior der Prior


def test_resolution_gets_finer_with_more_sites():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    widths = [m.fwhm(m.bayes_resolution(design, [int(round(k)) for k in np.linspace(0, 47, mm)])[:, 24]) for mm in (4, 8, 16, 48)]
    assert widths == sorted(widths, reverse=True) and widths[0] > 9.0 and widths[-1] < 2.5


# ----------------------------------------------------------------------------- Monotonie, Submodularität, Symmetrie

def test_adding_sites_never_increases_the_criteria():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    order = m.random_sites(list(range(48)), 12, 4)
    prev_a, prev_d = design.trace_p, design.logdet_p
    for k in range(1, 13):
        sub = order[:k]
        assert design.trace(sub) <= prev_a + 1e-9 and design.logdet(sub) <= prev_d + 1e-9
        prev_a, prev_d = design.trace(sub), design.logdet(sub)


def test_the_information_gain_of_the_d_criterion_is_submodular_on_samples():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    rng = SplitMix64(21)
    for _ in range(150):
        pick = [int(v) for v in np.argsort(rng.uniform(48))[:8]]
        small, large, c = pick[:2], pick[:6], pick[7]
        gain_small = design.logdet(small) - design.logdet(small + [c])
        gain_large = design.logdet(large) - design.logdet(large + [c])
        assert gain_small >= gain_large - 1e-8                                                           # abnehmender Grenzgewinn (−log det ist submodular)


def test_mirror_symmetry_of_the_criteria():
    a, s, p, sigma = _world()
    design = m.Design(a, p, sigma)
    for sites in ([2, 11, 30], [5, 6, 20, 41], [0, 47]):
        mirrored = [47 - i for i in sites]
        assert design.trace(mirrored) == pytest.approx(design.trace(sites), rel=1e-9) and design.logdet(mirrored) == pytest.approx(design.logdet(sites), rel=1e-9)


# ----------------------------------------------------------------------------- Zwei-Spitzen-Prüfung

def test_two_spikes_are_separated_without_regularization_and_blurred_together_with_a_huge_lambda():
    n = 48
    a, s, p = ev.world(n, 0.03)
    xt = np.zeros(n)
    xt[22], xt[26] = 1.0, 1.0
    clean = a @ xt
    for lam, expected in ((1e-6, True), (10.0, False)):
        xr = np.linalg.solve(a.T @ a + lam ** 2 * np.eye(n), a.T @ clean)
        assert m.two_spike_resolved(xr, 22, 4) is expected
    assert ev.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8) and ev.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
