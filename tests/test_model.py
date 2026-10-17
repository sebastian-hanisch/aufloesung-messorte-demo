"""Kernroutinen an der 3 x 3-Mini-Instanz von Hand (DEMO-PLAYBOOK §1b); jede Einheit einzeln."""

import math

import numpy as np
import pytest

import vpl_constants as C
import vpl_model as m
from inverse_generator import SplitMix64

TR_13, TR_12, TR_1, TR_2 = 1862.0 / 1768.0, 638.0 / 556.0, 3.0 - 0.46 / 0.47, 3.0 - 0.34 / 0.35


# ----------------------------------------------------------------------------- Prior und Kandidaten

def test_exp_kernel_and_prior_cov_by_hand():
    k = m.exp_kernel(np.array([0.0, 1.0]), 2.0)
    assert k == pytest.approx(np.array([[1.0, math.exp(-0.5)], [math.exp(-0.5), 1.0]]))
    p = m.prior_cov(np.array([0.0, 1.0]))
    assert p[0, 0] == pytest.approx(C.PRIOR_TAU ** 2 + 1e-10) and p[0, 1] == pytest.approx(C.PRIOR_TAU ** 2 * math.exp(-1.0 / C.PRIOR_ELL))


def test_candidates_are_every_third_point_and_symmetric():
    assert m.candidates(48) == list(range(1, 47, 3)) and len(m.candidates(48)) == 16 and m.candidates(24) == [1, 4, 7, 10, 13, 16, 19, 22]
    assert len(m.candidates(96)) == 32 and all(47 - c in m.candidates(48) for c in m.candidates(48))


# ----------------------------------------------------------------------------- Kriterien

def test_single_sensor_criteria_by_hand(mini_design):
    assert mini_design.trace([0]) == pytest.approx(TR_1) and mini_design.trace([2]) == pytest.approx(TR_1) and mini_design.trace([1]) == pytest.approx(TR_2)
    assert mini_design.logdet([0]) == pytest.approx(-math.log(47.0)) and mini_design.logdet([1]) == pytest.approx(-math.log(35.0))
    assert mini_design.trace_p == pytest.approx(3.0) and mini_design.logdet_p == pytest.approx(0.0, abs=1e-12)


def test_two_sensor_criteria_by_hand(mini_design):
    assert mini_design.trace([0, 2]) == pytest.approx(TR_13) and mini_design.logdet([0, 2]) == pytest.approx(-math.log(1768.0))
    assert mini_design.trace([0, 1]) == pytest.approx(TR_12) and mini_design.logdet([0, 1]) == pytest.approx(-math.log(556.0))
    assert mini_design.trace([2, 0]) == pytest.approx(TR_13)                                         # die Reihenfolge der Orte ist gleichgültig
    assert mini_design.value([0, 2], "A") == mini_design.trace([0, 2]) and mini_design.value([0, 2], "D") == mini_design.logdet([0, 2])
    assert mini_design.k.shape == mini_design.m2.shape == (3, 3) and mini_design.k == pytest.approx(mini_design.a @ mini_design.a.T)


def test_posterior_by_hand(mini, mini_design):
    a, x, b = mini
    gain, cov = mini_design.posterior([0, 2])
    assert np.trace(cov) == pytest.approx(TR_13) and cov[0, 0] == pytest.approx(281.0 / 1768.0) and cov[1, 1] == pytest.approx(1300.0 / 1768.0)
    assert cov == pytest.approx(np.linalg.inv(np.array([[38.0, 21.0, 12.0], [21.0, 19.0, 21.0], [12.0, 21.0, 38.0]])))
    assert gain.shape == (3, 2) and gain @ b[[0, 2]] == pytest.approx(np.linalg.solve(np.eye(3) + a[[0, 2]].T @ a[[0, 2]] / 0.01, a[[0, 2]].T @ b[[0, 2]] / 0.01))
    r = m.bayes_resolution(mini_design, [0, 1, 2])
    assert r == pytest.approx(m.tikhonov_resolution(a, 0.1))                                            # Prior I, sigma = 0,1: Bayes gleich Tikhonov mit lambda = 0,1


# ----------------------------------------------------------------------------- Entwürfe

def test_equispaced_by_hand():
    assert m.equispaced([10, 20, 30, 40], 2) == [10, 40] and m.equispaced([10, 20, 30, 40], 3) == [10, 30, 40] and m.equispaced([10, 20, 30, 40], 4) == [10, 20, 30, 40]
    assert m.equispaced([10, 20, 30, 40, 50], 1) == [30] and m.equispaced(m.candidates(48), 2) == [1, 46] and m.equispaced(m.candidates(48), 5) == [1, 13, 25, 34, 46]


def test_random_sites_is_a_sorted_reproducible_subset():
    cand = m.candidates(48)
    r = m.random_sites(cand, 5, 7)
    order = np.argsort(SplitMix64(7).uniform(16))
    assert r == sorted(cand[int(i)] for i in order[:5]) and r == sorted(r) and len(set(r)) == 5 and set(r) <= set(cand)
    assert m.random_sites(cand, 5, 7) == r and m.random_sites(cand, 5, 8) != r and m.random_sites(cand, 16, 3) == cand


def test_greedy_exchange_and_brute_force_by_hand(mini_design):
    cand = [0, 1, 2]
    assert m.greedy(mini_design, cand, 1, "A") == [0] and m.greedy(mini_design, cand, 2, "A") == [0, 2] and m.greedy(mini_design, cand, 2, "D") == [0, 2]
    assert m.greedy(mini_design, cand, 3, "A") == [0, 2, 1]
    sites, value, moves = m.exchange(mini_design, cand, [0, 1], "A")
    assert sites == [0, 2] and value == pytest.approx(TR_13) and moves == 1
    sites, value, moves = m.exchange(mini_design, cand, [0, 2], "A")
    assert sites == [0, 2] and moves == 0 and value == pytest.approx(TR_13)
    assert m.exchange(mini_design, cand, [1, 2], "D")[0] == [0, 2] and m.exchange(mini_design, cand, [1, 2], "D")[1] == pytest.approx(-math.log(1768.0))
    assert m.brute_force(mini_design, cand, 1, "A") == ([0], pytest.approx(TR_1)) and m.brute_force(mini_design, cand, 2, "D")[0] == [0, 2]
    assert m.brute_force(mini_design, cand, 2, "A") == ([0, 2], pytest.approx(TR_13)) and m.brute_force(mini_design, cand, 3, "A")[0] == [0, 1, 2]
    assert m.brute_force_count(16, 5) == 4368 and m.brute_force_count(3, 2) == 3


def test_all_subsets_by_hand(mini_design):
    subs, tr, ld = m.all_subsets(mini_design, [0, 1, 2], 2)
    assert subs == [(0, 1), (0, 2), (1, 2)] and tr == pytest.approx([TR_12, TR_13, TR_12]) and ld == pytest.approx([-math.log(556.0), -math.log(1768.0), -math.log(556.0)])


def test_better_ignores_ties_within_the_relative_tolerance():
    assert m._better(0.99, 1.0, 1e-9) and not m._better(1.0 - 1e-12, 1.0, 1e-9) and not m._better(1.0, 1.0, 1e-9) and m._better(-1000.5, -1000.0, 1e-9) and not m._better(-1000.0 - 1e-10, -1000.0, 1e-9)


def test_exchange_ignores_swaps_that_only_break_a_tie(mini_design, monkeypatch):
    cand = [0, 1, 2]
    monkeypatch.setattr(C, "EXCHANGE_TOL", 1.0)                                                      # riesige Toleranz: kein Tausch zählt
    assert m.exchange(mini_design, cand, [0, 1], "A")[2] == 0


# ----------------------------------------------------------------------------- Auflösung

def test_tikhonov_resolution_by_hand(mini):
    a, x, b = mini
    r = m.tikhonov_resolution(a, 0.1)
    assert r[0, 0] == pytest.approx(0.894135, abs=1e-6) and r[1, 1] == pytest.approx(0.663366, abs=1e-6) and np.trace(r) == pytest.approx(2.451637, abs=1e-6)
    assert r == pytest.approx(r.T) and r.sum(axis=1) == pytest.approx(np.full(3, 0.990099), abs=1e-6)             # (1, 1, 1) ist Eigenvektor: Mittelwert fast erhalten
    assert m.tikhonov_resolution(a, 0.0) == pytest.approx(np.eye(3), abs=1e-9)


def test_fwhm_by_hand():
    left = 2 - (1.0 - 0.5) / (1.0 - 0.2)
    right = 3 + (0.6 - 0.5) / (0.6 - 0.0)
    assert m.fwhm(np.array([0.0, 0.2, 1.0, 0.6, 0.0])) == pytest.approx(right - left) and right - left == pytest.approx(1.791667, abs=1e-6)
    assert m.fwhm(np.array([0.0, 1.0, 0.0])) == pytest.approx(1.0) and math.isnan(m.fwhm(np.array([1.0, 0.9, 0.8])))     # nan: nie unter die halbe Höhe
    assert math.isnan(m.fwhm(np.array([0.2, 0.9, 0.8]))) and math.isnan(m.fwhm(np.array([-1.0, -0.5, -2.0]))) and math.isnan(m.fwhm(np.array([0.0, 0.9, 1.0])))


def test_identified_directions_by_hand(mini):
    a = mini[0]
    assert m.identified_directions(m.Design(a, np.eye(3), 0.2), [0, 1, 2]) == 2                         # Eigenwerte s²/sigma² = 25, 6,25, 0,25
    assert m.identified_directions(m.Design(a, np.eye(3), 0.05), [0, 1, 2]) == 3                        # 400, 100, 4
    assert m.identified_directions(m.Design(a, np.eye(3), 0.05), [0]) == 1


def test_two_spike_resolved_by_hand():
    assert m.two_spike_resolved(np.array([0, 0, 1, 0.5, 1, 0, 0, 0.0]), 2, 2)
    assert not m.two_spike_resolved(np.array([0, 0, 1, 0.95, 1, 0, 0, 0.0]), 2, 2)                      # Tal nicht unter 0,9
    assert not m.two_spike_resolved(np.array([0, 0, 1, 0.5, 0.2, 0, 0, 0.0]), 2, 2)                     # nur ein lokales Maximum
    assert not m.two_spike_resolved(np.array([0, 0, 1.0, 0.0, 0.2, 0, 0, 0, 0.0]), 2, 2)                # zweiter Gipfel unter 30 % des Maximums
    assert m.two_spike_resolved(np.array([0, 0, 1.0, 0.0, 0.31, 0, 0, 0, 0.0]), 2, 2)


def test_fwhm_edge_cases_on_the_left_side():
    assert math.isnan(m.fwhm(np.array([0.9, 1.0, 0.0])))                 # links nie unter die halbe Höhe: nicht bestimmt
    assert math.isnan(m.fwhm(np.array([0.0, 1.0, 0.9])))                 # rechts nie unter die halbe Höhe
    assert m.fwhm(np.array([0.0, 0.5, 1.0, 0.5, 0.0])) == pytest.approx(2.0) and m.fwhm(np.array([0.0, 0.0, 1.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_two_spike_resolved_peak_positions_and_thresholds():
    assert m.two_spike_resolved(np.array([0, 1.0, 0.5, 1.0, 0, 0, 0.0]), 1, 2)                         # erster Gipfel am ersten inneren Punkt der Umgebung
    assert m.two_spike_resolved(np.array([0, 0, 1.0, 1.0, 0.5, 1.0, 0, 0.0]), 2, 3)                    # Plateau zählt als ein Gipfel (strikt links)
    assert not m.two_spike_resolved(np.array([0, 0, 1.0, 0.9, 1.0, 0, 0, 0.0]), 2, 2)                  # Tal genau 0,9 des kleineren Gipfels: nicht getrennt
    assert m.two_spike_resolved(np.array([0, 0, 1.0, 0.89, 1.0, 0, 0, 0.0]), 2, 2)
    assert not m.two_spike_resolved(np.array([0, 0, 1.0, 0.0, 0.3, 0, 0, 0.0]), 2, 2)                  # kleinerer Gipfel genau 30 % des Maximums: nicht getrennt


def test_fwhm_ignores_far_edges_and_is_nan_only_when_the_curve_stays_high_at_an_edge():
    assert math.isnan(m.fwhm(np.array([0.9, 1.0, 0.9]))) and math.isnan(m.fwhm(np.array([0.9, 1.0, 0.1, 0.9]))) and math.isnan(m.fwhm(np.array([0.9, 0.1, 1.0, 0.9])))
    assert m.fwhm(np.array([0.9, 0.1, 1.0, 0.1, 0.0])) == pytest.approx(1.111111, abs=1e-6)               # fern vom Maximum hoch, aber nicht verbunden
    assert m.fwhm(np.array([0.0, 0.1, 1.0, 0.1, 0.9])) == pytest.approx(1.111111, abs=1e-6)


def test_two_spike_peak_detection_compares_with_the_direct_neighbours_only():
    assert m.two_spike_resolved(np.array([0, 0, 1.0, 0.7, 0.1, 0.05, 0.6, 0.1, 0.0, 0.0]), 2, 4)        # Schulter hinter dem linken Gipfel ist kein eigener Gipfel
    assert m.two_spike_resolved(np.array([0, 0, 0.6, 0.1, 0.05, 0.1, 0.7, 1.0, 0.0, 0.0]), 2, 5)        # gespiegelt: Schulter vor dem rechten Gipfel


def test_two_spike_neighbourhood_includes_a_peak_at_its_last_inner_point():
    xr = np.zeros(20)
    xr[5], xr[9] = 1.0, 0.8                                                      # Umgebung der Spitzen bei 5 und 7: Punkte 2 bis 10, das zweite Maximum liegt am letzten inneren Punkt
    assert m.two_spike_resolved(xr, 5, 2)
    xr[9] = 0.0
    xr[10] = 0.8
    assert not m.two_spike_resolved(xr, 5, 2)                                    # außerhalb der Umgebung zählt es nicht
