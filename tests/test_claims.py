"""Aussagen aus README, Verdikten und Hilfetexten, einzeln an den festen Strömen gemessen (Seeds ab SEED_BASE). Ändert sich eine Zahl, muss der Text mit.
Linux-CI: in der letzten Stelle nichts festlegen; bei Gleichständen (Spiegelsymmetrie) den Wert prüfen, nicht die Orte."""

import pytest

import vpl_constants as C
import vpl_evaluation as ev


@pytest.fixture(scope="module")
def resolution():
    return ev.resolution_experiment()


@pytest.fixture(scope="module")
def nullspace():
    return ev.nullspace_experiment()


@pytest.fixture(scope="module")
def design():
    return ev.design_experiment()


@pytest.fixture(scope="module")
def prior():
    return ev.prior_phantom_experiment()


# ----------------------------------------------------------------------------- Instanz und Presets

def test_preset_numbers():
    std = ev.analyse(ev.Settings(**C.PRESETS["Standard"]))
    assert std.value == pytest.approx(4.566, abs=0.002) and std.logdet == pytest.approx(-172.51, abs=0.03) and std.err == pytest.approx(0.587, abs=0.01) and std.expected_err == pytest.approx(0.822, abs=0.01)
    assert std.fwhm_center == pytest.approx(8.8, abs=0.3) and std.tik_fwhm == pytest.approx(1.68, abs=0.03) and std.tik_trace == pytest.approx(32.7, abs=0.2) and std.directions == 5
    eq = ev.analyse(ev.Settings(**C.PRESETS["Gleichmäßig"]))
    assert eq.gap == pytest.approx(0.076, abs=0.003) and eq.value == pytest.approx(4.913, abs=0.003) and eq.err == pytest.approx(0.614, abs=0.01)
    gr = ev.analyse(ev.Settings(**C.PRESETS["Greedy"]))
    assert gr.gap == pytest.approx(0.082, abs=0.003) and gr.value == pytest.approx(4.939, abs=0.003)
    rnd = ev.analyse(ev.Settings(**C.PRESETS["Zufällig"]))
    assert rnd.gap == pytest.approx(0.254, abs=0.01) and rnd.random_mean == pytest.approx(5.69, abs=0.04)
    few = ev.analyse(ev.Settings(**C.PRESETS["Wenige Messorte"]))
    assert few.value == pytest.approx(6.868, abs=0.003) and few.fwhm_center == pytest.approx(10.0, abs=0.3) and few.nullity == 45
    prior = ev.analyse(ev.Settings(**C.PRESETS["Prior-Ziehung als Wahrheit"]))
    assert prior.err == pytest.approx(0.671, abs=0.02) and prior.expected_err == pytest.approx(0.747, abs=0.02)
    wide = ev.analyse(ev.Settings(**C.PRESETS["Breite Unschärfe, viel Rauschen"]))
    assert wide.fwhm_center == pytest.approx(9.82, abs=0.1) and wide.trace_r == pytest.approx(7.88, abs=0.05)
    assert ev.analyse(ev.Settings(w=0.03, noise=1e-2, m=8, design="equi")).fwhm_center == pytest.approx(7.47, abs=0.1)        # Vergleichswert im Hilfetext


# ----------------------------------------------------------------------------- Experiment 1

def test_resolution_numbers(resolution):
    tik = {r["lam"]: r for r in resolution["tik"]}
    assert [round(tik[lam]["fwhm"], 2) for lam in C.RES_LAMS] == pytest.approx([1.05, 1.26, 1.68, 2.50, 4.20], abs=0.02)
    assert [round(tik[lam]["trace"], 1) for lam in C.RES_LAMS] == pytest.approx([46.2, 40.1, 32.7, 22.6, 5.7], abs=0.1)
    assert [tik[lam]["diag"] for lam in C.RES_LAMS] == pytest.approx([0.95, 0.82, 0.67, 0.46, 0.12], abs=0.01) and tik[1e-2]["rowsum"] == pytest.approx(1.0, abs=1e-3) and tik[1.0]["rowsum"] == pytest.approx(0.5, abs=0.01)
    bayes = {r["noise"]: r for r in resolution["bayes"]}
    assert [round(bayes[nz]["fwhm"], 2) for nz in C.RES_NOISE] == pytest.approx([2.71, 1.88, 1.36], abs=0.02) and [round(bayes[nz]["trace"], 1) for nz in C.RES_NOISE] == pytest.approx([20.9, 30.3, 37.8], abs=0.1)
    assert all(bayes[nz]["trace"] == pytest.approx(bayes[nz]["sum_lam"], rel=1e-6) for nz in C.RES_NOISE) and [bayes[nz]["directions"] for nz in C.RES_NOISE] == [21, 30, 38]
    text = ev.verdict_resolution(resolution)[1]
    assert "von 1,05 auf 4,20 Zellen" in text and "von 46,2 auf 5,7" in text and "20,9 / 30,3 / 37,8" in text and "Stück 8" in text


def test_spike_numbers(resolution):
    spikes = {(r["w"], r["noise"]): r for r in resolution["spikes"]}
    d50 = [[spikes[(w, nz)]["d50"] for nz in (1e-1, 1e-2, 1e-3)] for w in C.SPIKE_WS]
    assert d50 == [[2, 2, 2], [3, 2, 2], [4, 3, 3], [5, 4, 3]]
    ratios = [r["ratio"] for r in resolution["spikes"]]
    assert 1.2 < min(ratios) < 1.4 and 1.9 < max(ratios) < 2.1 and 1.5 < sum(ratios) / len(ratios) < 1.7
    assert all(spikes[(w, 1e-1)]["d50"] >= spikes[(w, 1e-3)]["d50"] for w in C.SPIKE_WS) and all(spikes[(0.05, nz)]["d50"] >= spikes[(0.02, nz)]["d50"] for nz in (1e-1, 1e-2, 1e-3))
    assert "1,3- bis 2,0-Fachen" in ev.verdict_resolution(resolution)[1]


# ----------------------------------------------------------------------------- Experiment 2

def test_nullspace_numbers(nullspace):
    rows = {r["m"]: r for r in nullspace["rows"]}
    assert [rows[mm]["directions"] for mm in C.NULL_MS] == [4, 6, 8, 12, 16, 24, 30] and [rows[mm]["nullity"] for mm in C.NULL_MS] == [44, 42, 40, 36, 32, 24, 0]
    assert [round(rows[mm]["fwhm"], 1) for mm in C.NULL_MS] == pytest.approx([10.1, 8.8, 7.3, 5.2, 3.6, 2.7, 1.9], abs=0.1)
    assert [round(rows[mm]["trace"], 1) for mm in C.NULL_MS] == pytest.approx([4.0, 6.0, 8.0, 12.0, 16.0, 23.9, 30.3], abs=0.05) and all(rows[mm]["rank"] == mm for mm in C.NULL_MS)
    text = ev.verdict_nullspace(nullspace)[1]
    assert "4 / 12 / 24 gleichmäßigen Messorten sind 4 / 12 / 24 Richtungen bestimmt" in text and "44 / 36 / 24" in text and "von 10,1 auf 5,2 und 2,7" in text and "nur 30 Richtungen" in text


# ----------------------------------------------------------------------------- Experiment 3

def test_design_numbers(design):
    rows = {(r["noise"], r["m"]): r for r in design["rows"]}
    gaps = [rows[(1e-2, mm)]["greedy_a"] / rows[(1e-2, mm)]["opt_a"] - 1.0 for mm in C.DESIGN_MS]
    assert gaps == pytest.approx([0.0075, 0.0, 0.0528, 0.0816, 0.0444, 0.0544], abs=0.003)
    eq = [rows[(1e-2, mm)]["equi_a"] / rows[(1e-2, mm)]["opt_a"] - 1.0 for mm in C.DESIGN_MS]
    assert eq == pytest.approx([0.124, 0.125, 0.100, 0.076, 0.025, 0.019], abs=0.003)
    rnd = [rows[(1e-2, mm)]["random_a"] / rows[(1e-2, mm)]["opt_a"] - 1.0 for mm in C.DESIGN_MS]
    assert rnd == pytest.approx([0.055, 0.12, 0.184, 0.245, 0.278, 0.317], abs=0.02)
    assert [round(rows[(1e-2, mm)]["opt_a"], 2) for mm in C.DESIGN_MS] == pytest.approx([8.45, 6.87, 5.57, 4.57, 3.86, 2.80], abs=0.01) and rows[(1e-2, 5)]["worst_a"] / rows[(1e-2, 5)]["opt_a"] > 1.7
    assert rows[(1e-2, 6)]["equi_a"] < rows[(1e-2, 6)]["greedy_a"] and rows[(1e-2, 8)]["equi_a"] < rows[(1e-2, 8)]["greedy_a"] and rows[(1e-2, 5)]["equi_a"] > rows[(1e-2, 5)]["opt_a"]
    assert all(abs(r["exchange_a"] - r["opt_a"]) <= 1e-9 * r["opt_a"] and abs(r["exchange_d"] - r["opt_d"]) <= 1e-9 * abs(r["opt_d"]) for r in design["rows"]) and len(design["rows"]) == 18
    assert all(rows[(1e-3, mm)]["opt_a"] == pytest.approx(rows[(1e-1, mm)]["opt_a"], rel=0.03) for mm in C.DESIGN_MS)                  # die Optima hängen kaum vom Rauschen ab
    assert [round(rows[(1e-2, mm)]["greedy_d"] - rows[(1e-2, mm)]["opt_d"], 2) for mm in (5, 8)] == pytest.approx([0.24, 0.63], abs=0.05)
    text = ev.verdict_design(design)[1]
    assert "um 0,0 bis 8,2 % über dem Brute-Force-Optimum" in text and "um 1,9 bis 12,5 %" in text and "in 18 von 18 Fällen" in text and "im Mittel um 6 bis 32 %" in text


def test_wide_candidate_numbers(design):
    wide = {r["m"]: r for r in design["wide"]}
    assert [round(wide[mm]["greedy"], 2) for mm in C.WIDE_MS] == pytest.approx([4.04, 2.88, 1.76], abs=0.02) and [round(wide[mm]["exchange_greedy"], 2) for mm in C.WIDE_MS] == pytest.approx([3.76, 2.74, 1.70], abs=0.02)
    assert all(wide[mm]["exchange_greedy"] == pytest.approx(wide[mm]["exchange_equi"], rel=1e-6) for mm in C.WIDE_MS) and [round(wide[mm]["equi"], 2) for mm in C.WIDE_MS] == pytest.approx([4.11, 2.87, 1.73], abs=0.02)


# ----------------------------------------------------------------------------- Experiment 4

def test_prior_phantom_numbers(prior):
    assert prior["spearman_phantom_a"] == pytest.approx(0.05, abs=0.05) and prior["spearman_phantom_d"] == pytest.approx(0.05, abs=0.05) and prior["spearman_prior_a"] == pytest.approx(0.85, abs=0.05)
    assert prior["a_opt_err"] == pytest.approx(0.588, abs=0.005) and prior["d_opt_err"] == pytest.approx(0.578, abs=0.005) and prior["best_err"] == pytest.approx(0.405, abs=0.005) and prior["best"] == [10, 13, 22, 25, 40]
    assert prior["median_err"] == pytest.approx(0.677, abs=0.01) and prior["worst_err"] == pytest.approx(0.982, abs=0.01) and prior["equi_err"] == pytest.approx(0.616, abs=0.01)
    assert 900 < prior["rank_a_phantom"] < 1100 and 800 < prior["rank_d_phantom"] < 1000 and 15 < prior["rank_a_prior"] < 50
    oracle = {o["name"]: o for o in prior["oracle"]}
    assert all(0.97 < o["mse"] / o["trace"] < 1.03 for o in oracle.values()) and oracle["A-Optimum"]["trace"] == pytest.approx(4.566, abs=0.002) and oracle["schlechtester"]["trace"] == pytest.approx(8.00, abs=0.02)
    text = ev.verdict_prior(prior)[1]
    assert "Verhältnis 1,00 beim A-Optimum" in text and "Rangkorrelation" in text and "Beim Phantom ist die Rangkorrelation 0,05" in text and "mit 58,8 % Fehler" in text and "40,5 %" in text


def test_a_und_d_optimum_unterscheiden_sich_nur_bei_wenigen_messorten(design):
    rows = {r["m"]: r for r in design["rows"] if r["noise"] == 1e-2}
    spiegel = lambda sites: sorted(C.DEFAULT_N - 1 - i for i in sites)
    for mm in (2, 3, 4):
        a, d = sorted(rows[mm]["opt_a_sites"]), sorted(rows[mm]["opt_d_sites"])
        assert d != a and d != spiegel(a), mm
    for mm in (5, 6, 8):
        a, d = sorted(rows[mm]["opt_a_sites"]), sorted(rows[mm]["opt_d_sites"])
        assert d == a or d == spiegel(a), mm
    assert sorted(rows[3]["opt_a_sites"]) == [7, 22, 37] and sorted(rows[3]["opt_d_sites"]) == [4, 22, 43]
    assert rows[5]["greedy_a"] > rows[5]["equi_a"] and rows[4]["greedy_a"] < rows[4]["equi_a"]


def test_rangkorrelation_bei_mehr_prior_ziehungen(monkeypatch):
    monkeypatch.setattr(C, "PRIOR_REPS", 1000)
    res = ev.prior_phantom_experiment()
    assert res["spearman_prior_a"] == pytest.approx(0.987, abs=0.004) and res["rank_a_prior"] == 5
    assert sorted(res["d_opt"]) == sorted(C.DEFAULT_N - 1 - i for i in res["a_opt"])
