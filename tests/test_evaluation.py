"""Auswertung: Formatierung, Welt und Instanz, Analyse, Verdikte (Art und Text, Schwellen an handgesetzten Werten), Form der Experimente und ihre Reproduzierbarkeit."""

import dataclasses
import math

import numpy as np
import pytest

import vpl_constants as C
import vpl_evaluation as ev
import vpl_model as model
from inverse_generator import SplitMix64, blurred_exact, grid, operator, phantom


# ----------------------------------------------------------------------------- Formatierung

def test_formatting_helpers():
    assert ev.de(-1.234, 2) == "−1,23" and ev.sci(2.5e9) == "2,5·10⁹" and ev.sci(3.0e-12) == "3,0·10⁻¹²" and ev.sci(0.0) == "0,0" and ev.sci(float("inf")) == "unendlich" and ev.sci(9.96) == "1,0·10¹"
    assert [ev.noise_label(v) for v in C.NOISE_CHOICES] == ["0,1 %", "1 %", "10 %"]
    assert ev.pct(0.0761) == "+7,6 %" and ev.pct(-0.0123) == "−1,2 %" and ev.pct(-1e-16) == "0,0 %" and ev.pct(0.0004) == "0,0 %" and ev.pct(0.0006) == "+0,1 %" and ev.pct(0.0, 0) == "0 %" and ev.pct(-0.004) == "−0,4 %" and ev.pct(0.004) == "+0,4 %"
    assert ev.width_text(1.2345) == "1,23" and ev.width_text(float("nan")) == "–" and ev.sites_text([4, 13, 25]) == "[4, 13, 25]" and ev.sites_text(np.array([1, 2])) == "[1, 2]"


def test_err_pct_digits_and_boundaries():
    assert [ev.err_pct(v) for v in (2.58, 0.1188, 0.0399, 0.0087, 8.7e-4, 4471.0, 0.57)] == ["258 %", "11,9 %", "4,0 %", "0,87 %", "0,09 %", "4,5·10³-fach", "57,0 %"]
    assert ev.err_pct(10.0) == "1,0·10¹-fach" and ev.err_pct(9.99) == "999 %" and ev.err_pct(0.995) == "100 %" and ev.err_pct(0.994) == "99,4 %"
    assert ev.err_pct(0.0095) == "0,9 %" and ev.err_pct(0.0094) == "0,94 %" and ev.err_pct(0.0001) == "0,01 %" and ev.err_pct(0.00009) == "9,0·10⁻³ %" and ev.err_pct(float("inf")) == "unendlich"


def test_rel_err_spearman_rank_of_by_hand():
    assert ev.rel_err(np.array([3.0, 4.0]), np.array([0.0, 5.0])) == pytest.approx(math.sqrt(10.0) / 5.0) and ev.rel_err(np.ones(3), np.ones(3)) == 0.0
    assert ev.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8) and ev.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0) and ev.spearman([5.0, 1.0, 3.0], [50.0, 10.0, 30.0]) == pytest.approx(1.0)
    assert ev.rank_of(2.0, np.array([3.0, 1.0, 2.0, 5.0])) == 2 and ev.rank_of(0.5, np.array([3.0, 1.0])) == 1 and ev.rank_of(9.0, np.array([3.0, 1.0])) == 3


# ----------------------------------------------------------------------------- Welt und Instanz

def test_world_and_noise_sigma():
    a, s, p = ev.world(48, 0.03)
    assert a == pytest.approx(operator(48, 0.03)) and s == pytest.approx(grid(48)) and p == pytest.approx(model.prior_cov(grid(48)))
    assert ev.noise_sigma(48, 0.03, 1e-2) == pytest.approx(1e-2 * float(np.sqrt(np.mean(blurred_exact(grid(48), 0.03) ** 2))))


def test_instance_for_the_phantom_and_for_a_prior_draw():
    x, clean, e, sigma = ev.instance(48, 0.03, 1e-2, "phantom", 5)
    assert x == pytest.approx(phantom(grid(48))) and clean == pytest.approx(blurred_exact(grid(48), 0.03)) and e == pytest.approx(SplitMix64(5).normal(48) * sigma) and sigma == ev.noise_sigma(48, 0.03, 1e-2)
    x2, clean2, e2, sigma2 = ev.instance(48, 0.03, 1e-2, "prior", 5)
    a, s, p = ev.world(48, 0.03)
    assert x2 == pytest.approx(np.linalg.cholesky(p) @ SplitMix64(6).normal(48)) and clean2 == pytest.approx(a @ x2) and e2 == pytest.approx(e) and sigma2 == sigma
    assert not np.array_equal(ev.instance(48, 0.03, 1e-2, "prior", 6)[0], x2) and np.array_equal(ev.instance(48, 0.03, 1e-2, "prior", 5)[0], x2)


def test_default_settings_are_the_standard_preset():
    assert ev.Settings(**C.PRESETS["Standard"]) == ev.Settings()


# ----------------------------------------------------------------------------- Analyse

def test_analysis_fields_of_the_standard_instance():
    a = ev.analyse(ev.Settings())
    assert a.m == 5 and a.cand == list(range(1, 47, 3)) and a.value == pytest.approx(4.5659, abs=1e-3) and len(a.sites) == 5 and set(a.sites) <= set(a.cand)      # die Orte: 22 oder 25 (Spiegelsymmetrie)
    assert a.ref_kind == "Brute Force" and a.ref_value == pytest.approx(4.5659, abs=1e-3) and abs(a.gap) < 1e-9 and a.value == pytest.approx(a.trace) and len(a.ref_sites) == 5
    assert a.post_sd.shape == a.prior_sd.shape == a.est.shape == a.x.shape == (48,) and a.data.shape == (5,) and a.directions == 5 and a.nullity == 43
    assert a.err == pytest.approx(ev.rel_err(a.est, a.x)) and a.expected_err == pytest.approx(math.sqrt(a.trace) / float(np.linalg.norm(a.x))) and a.trace_r == pytest.approx(5.0, abs=0.01)
    assert a.equi_value > a.value and a.random_mean > a.equi_value and a.logdet == pytest.approx(-172.51, abs=0.05)
    assert a.res_center.shape == a.res_edge.shape == a.tik_center.shape == (48,) and a.fwhm_center > 5.0 and a.tik_fwhm == pytest.approx(1.68, abs=0.05) and a.tik_trace == pytest.approx(32.7, abs=0.2)


def test_each_design_and_criterion_picks_the_documented_sites():
    cand = model.candidates(48)
    base = ev.Settings()
    assert ev.analyse(dataclasses.replace(base, design="equi")).sites == model.equispaced(cand, 5) == [1, 13, 25, 34, 46]
    rnd = ev.analyse(dataclasses.replace(base, design="random"))
    assert rnd.sites == model.random_sites(cand, 5, base.seed + 5) and rnd.value > ev.analyse(base).value
    g = ev.analyse(dataclasses.replace(base, design="greedy"))
    assert g.gap > 0.07 and len(g.sites) == 5 and g.sites == sorted(g.sites) and g.value == pytest.approx(4.9386, abs=2e-3)
    d = ev.analyse(dataclasses.replace(base, crit="D"))
    assert d.value == pytest.approx(d.logdet) and abs(d.gap) < 1e-9 and d.ref_value == pytest.approx(-172.51, abs=0.05) and d.value != pytest.approx(d.trace)
    eq_d = ev.analyse(dataclasses.replace(base, design="equi", crit="D"))
    assert eq_d.gap > 0.0 and eq_d.gap == pytest.approx(eq_d.value - eq_d.ref_value)


def test_brute_force_limit_clamping_and_the_prior_truth():
    big = ev.analyse(ev.Settings(n=96, m=12, design="equi"))
    assert big.ref_kind == "Austausch" and big.m == 12 and len(big.cand) == 32 and big.gap >= -1e-9
    small = ev.analyse(ev.Settings(n=24, m=12))
    assert small.m == 8 and len(small.sites) == 8 and small.ref_kind == "Brute Force"
    pr = ev.analyse(ev.Settings(truth="prior"))
    assert pr.x == pytest.approx(ev.instance(48, 0.03, 1e-2, "prior", 11)[0]) and pr.err == pytest.approx(ev.rel_err(pr.est, pr.x))


def test_resolution_and_directions_follow_the_number_of_sites():
    few = ev.analyse(ev.Settings(m=3, design="equi"))
    many = ev.analyse(ev.Settings(m=12, design="equi"))
    assert few.directions == 3 and many.directions == 12 and few.fwhm_center > many.fwhm_center and few.nullity == 45 and many.nullity == 36
    assert few.post_sd.mean() > many.post_sd.mean() and few.trace > many.trace


# ----------------------------------------------------------------------------- Verdikte

def _variant(a, **changes):
    return dataclasses.replace(a, **changes)


def test_verdict_instance_thresholds_and_texts():
    a = ev.analyse(ev.Settings())
    kind, text = ev.verdict_instance(a)
    assert kind == "success" and "Der Entwurf liegt am Optimum" in text and "Austausch, 5 Messorte" in text and "Bestimmt sind 5 von 48 Richtungen (Nullraum 43)" in text
    assert "Fehler für das Phantom 58,7 %" in text and "Brute Force: " in text
    assert ev.verdict_instance(_variant(a, gap=C.GAP_OK))[0] == "success" and ev.verdict_instance(_variant(a, gap=C.GAP_OK + 1e-6))[0] == "warning"
    warn = ev.verdict_instance(_variant(a, gap=0.08))[1]
    assert "Das A-Kriterium (Spur der Posterior-Kovarianz) liegt um mehr als 3 % über dem Optimum" in warn and "+8,0 %" in warn
    d = ev.analyse(ev.Settings(crit="D"))
    assert ev.verdict_instance(_variant(d, gap=math.log1p(C.GAP_OK)))[0] == "success" and ev.verdict_instance(_variant(d, gap=math.log1p(C.GAP_OK) + 1e-6))[0] == "warning"
    assert "Die Determinante der Posterior-Kovarianz liegt um mehr als das 1,03-Fache über dem Optimum" in ev.verdict_instance(_variant(d, gap=0.5))[1] and "Determinante ×1,65" in ev.verdict_instance(_variant(d, gap=0.5))[1]
    pr = ev.analyse(ev.Settings(truth="prior"))
    assert "Fehler für die Prior-Ziehung" in ev.verdict_instance(pr)[1]


def test_gap_text():
    assert ev.gap_text(0.0761, "A") == "+7,6 %" and ev.gap_text(math.log(2.0), "D") == "Determinante ×2,00" and ev.gap_text(0.0, "D") == "Determinante ×1,00"


# ----------------------------------------------------------------------------- Experimente (Form und Reproduzierbarkeit)

def test_resolution_experiment_shape_and_identities():
    res = ev.resolution_experiment()
    assert [r["lam"] for r in res["tik"]] == list(C.RES_LAMS) and [r["noise"] for r in res["bayes"]] == list(C.RES_NOISE) and len(res["spikes"]) == len(C.SPIKE_WS) * 3
    assert all(r["trace"] == pytest.approx(r["sum_lam"], rel=1e-6) for r in res["bayes"]) and [r["directions"] for r in res["bayes"]] == [21, 30, 38]
    assert all(res["tik"][i]["fwhm"] < res["tik"][i + 1]["fwhm"] and res["tik"][i]["trace"] > res["tik"][i + 1]["trace"] for i in range(4))
    for r in res["spikes"]:
        assert len(r["shares"]) == C.SPIKE_MAX_D and r["d50"] is not None and r["shares"][r["d50"] - 1] >= 0.5 and (r["d50"] == 1 or r["shares"][r["d50"] - 2] < 0.5)
    assert [r["noise"] for r in res["spikes"]][:3] == [1e-3, 1e-2, 1e-1] and res == ev.resolution_experiment() and ev.verdict_resolution(res)[0] == "info"


def test_nullspace_experiment_shape():
    res = ev.nullspace_experiment()
    assert [r["m"] for r in res["rows"]] == list(C.NULL_MS) and all(r["rank"] == r["m"] and r["nullity"] == 48 - r["m"] for r in res["rows"])
    assert [r["directions"] for r in res["rows"]][:6] == [4, 6, 8, 12, 16, 24] and res["rows"][-1]["directions"] == 30 and ev.verdict_nullspace(res)[0] == "info"


def test_design_experiment_shape_and_invariants(monkeypatch):
    monkeypatch.setattr(C, "DESIGN_MS", (2, 3))
    monkeypatch.setattr(C, "DESIGN_NOISE", (1e-2,))
    monkeypatch.setattr(C, "RANDOM_DRAWS", 20)
    monkeypatch.setattr(C, "WIDE_MS", (6,))
    res = ev.design_experiment()
    assert len(res["rows"]) == 2 and res["n_cand"] == 16 and len(res["wide"]) == 1 and [r["count"] for r in res["rows"]] == [120, 560]
    for r in res["rows"]:
        assert r["opt_a"] <= min(r["greedy_a"], r["exchange_a"], r["equi_a"], r["random_a"]) + 1e-9 and r["opt_a"] <= r["worst_a"] and r["opt_d"] <= min(r["greedy_d"], r["exchange_d"], r["equi_d"]) + 1e-9
        assert r["exchange_a"] == pytest.approx(r["opt_a"], rel=1e-9) and r["exchange_d"] == pytest.approx(r["opt_d"], rel=1e-9)
    w = res["wide"][0]
    assert w["exchange_greedy"] <= w["greedy"] and w["exchange_equi"] <= w["equi"] and res == ev.design_experiment()


def test_prior_phantom_experiment_shape():
    res = ev.prior_phantom_experiment()
    assert res["count"] == 4368 and len(res["tr"]) == len(res["err_phantom"]) == len(res["err_prior"]) == 4368 and [o["name"] for o in res["oracle"]] == ["A-Optimum", "gleichmäßig", "schlechtester"]
    assert min(res["tr"]) == pytest.approx(res["oracle"][0]["trace"]) and max(res["tr"]) == pytest.approx(res["oracle"][2]["trace"]) and res["best_err"] == pytest.approx(min(res["err_phantom"]))
    assert res["rank_a_phantom"] == int((np.array(res["err_phantom"]) < res["a_opt_err"]).sum()) + 1 and res["worst_err"] == pytest.approx(max(res["err_phantom"])) and res["median_err"] == pytest.approx(np.median(res["err_phantom"]))
    assert res == ev.prior_phantom_experiment() and ev.verdict_prior(res)[0] == "warning"


def test_verdicts_of_the_experiments_on_hand_built_results():
    rows = [{"noise": 1e-2, "m": mm, "opt_a": 4.0, "greedy_a": 4.0 * (1.0 + 0.01 * mm), "equi_a": 4.0 * (1.0 + 0.02 * mm), "random_a": 4.0 * (1.0 + 0.05 * mm), "exchange_a": 4.0, "worst_a": 8.0}
            for mm in C.DESIGN_MS]
    kind, text = ev.verdict_design({"rows": rows})
    assert kind == "warning" and "Greedy (A-Kriterium) um 2,0 bis 8,0 % über dem Brute-Force-Optimum" in text and "gleichmäßige Orte um 4,0 bis 16,0 %" in text and "um 10 bis 40 %" in text
    assert "in 6 von 6 Fällen" in text
    rows[2]["exchange_a"] = 4.1
    assert "in 5 von 6 Fällen" in ev.verdict_design({"rows": rows})[1]
