"""Auswertung: Formatierung, Welt und Instanz, die vier Experimente über feste Ströme und die Verdikte. Nur numpy, kein Streamlit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import vpl_constants as C
import vpl_model as model
from inverse_generator import SplitMix64, blurred_exact, grid, operator, phantom

_SUPER = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


# ----------------------------------------------------------------------------- Formatierung

def de(x: float, digits: int = 2) -> str:
    """Zahl mit deutschem Dezimalkomma und typografischem Minuszeichen."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def sci(x: float, digits: int = 1) -> str:
    """Zahl in Zehnerpotenz-Schreibweise, z. B. 2,5·10⁹."""
    if x == 0.0 or not math.isfinite(x):
        return de(x, digits) if math.isfinite(x) else "unendlich"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10.0 ** e
    if round(abs(m), digits) >= 10.0:
        m, e = m / 10.0, e + 1
    return f"{de(m, digits)}·10{str(e).translate(_SUPER)}"


def err_pct(err: float) -> str:
    """Fehler als Prozent der Signalnorm: ab 100 Prozent ohne, ab 1 Prozent mit einer, ab 0,01 Prozent mit zwei Stellen, darunter als Zehnerpotenz;
    ab dem Zehnfachen der Signalnorm als Vielfaches."""
    if not math.isfinite(err):
        return "unendlich"
    if err >= 10.0:
        return f"{sci(err)}-fach"
    x = 100.0 * err
    if x >= 99.5:
        return f"{de(x, 0)} %"
    if x >= 0.95:
        return f"{de(x, 1)} %"
    if x >= 0.01:
        return f"{de(x, 2)} %"
    return f"{sci(x)} %"


def noise_label(v: float) -> str:
    """Rauschstufe als Prozent des Effektivwerts, z. B. 0,1 %."""
    return de(100.0 * v, 4).rstrip("0").rstrip(",") + " %" if v > 0.0 else "0 %"


def pct(x: float, digits: int = 1) -> str:
    """Anteil (0,05 = 5 %) mit Vorzeichen für Abweichungen: „+5,0 %“."""
    v = round(100.0 * x, digits)
    if v == 0.0:
        return de(0.0, digits) + " %"
    return ("+" if v > 0 else "−") + de(abs(v), digits) + " %"


def width_text(x: float) -> str:
    """Halbwertsbreite in Zellen; „–“, wenn sie nicht bestimmt ist."""
    return "–" if not math.isfinite(x) else de(x, 2)


def sites_text(sites) -> str:
    """Messorte als Liste ganzer Zahlen, z. B. „[4, 13, 25]“."""
    return "[" + ", ".join(str(int(v)) for v in sites) + "]"


def rel_err(x: np.ndarray, xt: np.ndarray) -> float:
    """Fehler in der 2-Norm relativ zur Signalnorm."""
    return float(np.linalg.norm(x - xt) / np.linalg.norm(xt))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rangkorrelation (Pearson-Korrelation der Ränge; bei Gleichständen werden die Ränge der Reihenfolge nach vergeben)."""
    rx = np.argsort(np.argsort(np.asarray(x, dtype=float))).astype(float)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=float))).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def rank_of(value: float, values: np.ndarray) -> int:
    """Rang von `value` unter `values` (1 = kleinster)."""
    return int((np.asarray(values) < value).sum()) + 1


# ----------------------------------------------------------------------------- Welt und Instanz

@lru_cache(maxsize=32)
def world(n: int, w: float):
    """(a, s, p): Operator, Gitter, Prior-Kovarianz."""
    s = grid(n)
    return operator(n, w), s, model.prior_cov(s)


def noise_sigma(n: int, w: float, noise: float) -> float:
    """Absolute Standardabweichung des Rauschens: `noise` mal Effektivwert der exakten unscharfen Funktion (wie in Stück 1 bis 8)."""
    return float(noise) * float(np.sqrt(np.mean(blurred_exact(grid(n), w) ** 2)))


@lru_cache(maxsize=64)
def instance(n: int, w: float, noise: float, truth: str, seed: int):
    """(x, clean, e, sigma): Wahrheit, rauschfreie Daten an allen n Orten, Rauschen (n,), absolutes Rauschen. `phantom`: ehrliche Daten aus der analytischen Unschärfe; `prior`: Wahrheit ist
    eine Prior-Ziehung, Daten A x (das Modell stimmt)."""
    a, s, p = world(n, w)
    sigma = noise_sigma(n, w, noise)
    e = SplitMix64(seed).normal(n) * sigma
    if truth == "prior":
        x = np.linalg.cholesky(p) @ SplitMix64(seed + 1).normal(n)
        return x, a @ x, e, sigma
    return phantom(s), blurred_exact(s, w), e, sigma


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    w: float = C.DEFAULT_W
    noise: float = C.DEFAULT_NOISE
    m: int = C.DEFAULT_M
    design: str = C.DEFAULT_DESIGN
    crit: str = C.DEFAULT_CRITERION
    lam: float = C.DEFAULT_LAM
    truth: str = "phantom"
    seed: int = C.DEFAULT_SEED


@dataclass
class Analysis:
    settings: Settings
    s: np.ndarray
    x: np.ndarray
    clean: np.ndarray
    sigma: float
    m: int                    # tatsächliche Zahl der Messorte (höchstens die Zahl der Kandidaten)
    cand: list
    sites: list
    trace: float              # tr Gamma_S
    logdet: float             # log det Gamma_S
    value: float              # Wert des gewählten Kriteriums
    ref_value: float          # Referenz: Brute-Force-Optimum, sonst Austausch aus gleichmäßigem Start
    ref_sites: list
    ref_kind: str             # "Brute Force" oder "Austausch"
    gap: float                # A: relativer Abstand zur Referenz; D: Differenz in log det (Determinantenfaktor e^gap)
    equi_value: float
    random_mean: float
    post_sd: np.ndarray
    prior_sd: np.ndarray
    est: np.ndarray           # Posterior-Mittel aus den Daten an den Messorten
    data: np.ndarray          # Daten an den Messorten
    err: float                # Fehler des Posterior-Mittels gegen die Wahrheit
    expected_err: float       # sqrt(tr Gamma) relativ zur Signalnorm: der Fehler, den das Modell erwartet
    res_center: np.ndarray    # Spalten der Auflösungsmatrix (Bayes) in der Mitte und nahe dem Rand
    res_edge: np.ndarray
    tik_center: np.ndarray    # Spalte der Tikhonov-Auflösung (alle Orte, lam) in der Mitte
    fwhm_center: float
    fwhm_edge: float
    trace_r: float            # Spur der Auflösungsmatrix: effektive Freiheitsgrade
    directions: int
    nullity: int
    tik_fwhm: float
    tik_trace: float


def edge_index(n: int) -> int:
    """Gitterpunkt nahe dem Rand, an dem die Auflösung geprüft wird (zwei Zellen vom Rand)."""
    return 2


def analyse(settings: Settings) -> Analysis:
    st = settings
    a, s, p = world(st.n, st.w)
    x, clean, e, sigma = instance(st.n, st.w, st.noise, st.truth, st.seed)
    design = model.Design(a, p, sigma)
    cand = model.candidates(st.n)
    m = min(st.m, len(cand))
    eq = model.equispaced(cand, m)
    if st.design == "equi":
        sites = eq
    elif st.design == "random":
        sites = model.random_sites(cand, m, st.seed + 5)
    elif st.design == "greedy":
        sites = sorted(model.greedy(design, cand, m, st.crit))
    else:
        sites = model.exchange(design, cand, eq, st.crit)[0]
    if model.brute_force_count(len(cand), m) <= C.BRUTE_MAX:
        ref_sites, ref_value = model.brute_force(design, cand, m, st.crit)
        ref_kind = "Brute Force"
    else:
        ref_sites, ref_value, _ = model.exchange(design, cand, eq, st.crit)
        ref_kind = "Austausch"
    value = design.value(sites, st.crit)
    gap = value / ref_value - 1.0 if st.crit == "A" else value - ref_value
    gain, cov = design.posterior(sites)
    data = (clean + e)[sites]
    est = gain @ data
    rand_vals = [design.value(model.random_sites(cand, m, C.SEED_BASE + 31000 + k), st.crit) for k in range(C.RANDOM_DRAWS)]
    r = gain @ a[sites]
    ci, ei = st.n // 2, edge_index(st.n)
    tik = model.tikhonov_resolution(a, st.lam)
    return Analysis(
        settings=st, s=s, x=x, clean=clean, sigma=sigma, m=m, cand=cand, sites=sites, trace=design.trace(sites), logdet=design.logdet(sites), value=value, ref_value=ref_value,
        ref_sites=ref_sites, ref_kind=ref_kind, gap=float(gap), equi_value=design.value(eq, st.crit), random_mean=float(np.mean(rand_vals)), post_sd=np.sqrt(np.maximum(np.diag(cov), 0.0)),
        prior_sd=np.sqrt(np.diag(p)), est=est, data=data, err=rel_err(est, x), expected_err=math.sqrt(design.trace(sites)) / float(np.linalg.norm(x)), res_center=r[:, ci], res_edge=r[:, ei],
        tik_center=tik[:, ci], fwhm_center=model.fwhm(r[:, ci]), fwhm_edge=model.fwhm(r[:, ei]), trace_r=float(np.trace(r)), directions=model.identified_directions(design, sites),
        nullity=st.n - int(np.linalg.matrix_rank(a[sites])), tik_fwhm=model.fwhm(tik[:, ci]), tik_trace=float(np.trace(tik)),
    )


# ----------------------------------------------------------------------------- Experiment 1: Auflösungsmatrix

def resolution_experiment() -> dict:
    """Teil 1: Auflösungsmatrizen bei allen n = 48 Orten (Tikhonov über lam, Bayes über das Rauschen); Teil 2: kleinster Abstand d50, bei dem zwei gleich hohe Spitzen in der Hälfte der
    SPIKE_REPS Wiederholungen getrennt werden (Tikhonov mit dem je Wiederholung besten lam), gegen die Halbwertsbreite von R(lam*)."""
    n = C.DEFAULT_N
    a, s, p = world(n, C.DEFAULT_W)
    tik = []
    for lam in C.RES_LAMS:
        r = model.tikhonov_resolution(a, lam)
        tik.append({"lam": lam, "fwhm": model.fwhm(r[:, n // 2]), "fwhm_edge": model.fwhm(r[:, edge_index(n)]), "trace": float(np.trace(r)), "diag": float(r[n // 2, n // 2]), "rowsum": float(r[n // 2].sum())})
    bayes = []
    for noise in C.RES_NOISE:
        sigma = noise_sigma(n, C.DEFAULT_W, noise)
        design = model.Design(a, p, sigma)
        r = model.bayes_resolution(design, list(range(n)))
        ev = np.linalg.eigvalsh(design.k / sigma ** 2)
        bayes.append({"noise": noise, "fwhm": model.fwhm(r[:, n // 2]), "fwhm_edge": model.fwhm(r[:, edge_index(n)]), "trace": float(np.trace(r)), "sum_lam": float(np.sum(ev / (1.0 + ev))),
                      "directions": int((ev > 1.0).sum())})
    spikes = []
    for w in C.SPIKE_WS:
        aw, sw, pw = world(n, w)
        rs = {lam: model.tikhonov_resolution(aw, lam) for lam in C.SPIKE_LAMS}
        sol = {lam: np.linalg.solve(aw.T @ aw + lam ** 2 * np.eye(n), aw.T) for lam in C.SPIKE_LAMS}
        for noise in sorted(C.RES_NOISE):
            shares, widths = [], []
            for d in range(1, C.SPIKE_MAX_D + 1):
                i0 = n // 2 - d // 2
                xt = np.zeros(n)
                xt[i0] = 1.0
                xt[i0 + d] = 1.0
                clean = aw @ xt
                sigma = noise * float(np.sqrt(np.mean(clean ** 2)))
                rng = SplitMix64(C.SEED_BASE + 900 + d)
                ok, fw = 0, []
                for _ in range(C.SPIKE_REPS):
                    b = clean + rng.normal(n) * sigma
                    best = min(C.SPIKE_LAMS, key=lambda lam: np.linalg.norm(sol[lam] @ b - xt))
                    ok += int(model.two_spike_resolved(sol[best] @ b, i0, d))
                    fw.append(model.fwhm(rs[best][:, n // 2]))
                shares.append(ok / C.SPIKE_REPS)
                widths.append(float(np.nanmedian(fw)))
            d50 = next((d for d, v in zip(range(1, C.SPIKE_MAX_D + 1), shares) if v >= 0.5), None)
            spikes.append({"w": w, "noise": noise, "d50": d50, "shares": shares, "fwhm_d50": None if d50 is None else widths[d50 - 1], "ratio": None if d50 is None else d50 / widths[d50 - 1]})
    return {"tik": tik, "bayes": bayes, "spikes": spikes, "n": n}


# ----------------------------------------------------------------------------- Experiment 2: Nullraum und Messorte

def nullspace_experiment() -> dict:
    """Bayessche Auflösung bei m gleichmäßigen Messorten über alle n Gitterpunkte (Rauschen NULL_NOISE): Rang, Nullraum, Spur, Halbwertsbreite, bestimmte Richtungen."""
    n = C.DEFAULT_N
    a, s, p = world(n, C.DEFAULT_W)
    design = model.Design(a, p, noise_sigma(n, C.DEFAULT_W, C.NULL_NOISE))
    rows = []
    for m in C.NULL_MS:
        sites = [int(round(k)) for k in np.linspace(0, n - 1, m)]
        r = model.bayes_resolution(design, sites)
        sv = np.linalg.svd(a[sites], compute_uv=False)
        rows.append({"m": m, "rank": int((sv > 1e-10 * sv[0]).sum()), "nullity": n - int((sv > 1e-10 * sv[0]).sum()), "trace": float(np.trace(r)), "fwhm": model.fwhm(r[:, n // 2]),
                     "directions": model.identified_directions(design, sites), "smin_ratio": float(sv[-1] / sv[0])})
    return {"rows": rows, "n": n, "noise": C.NULL_NOISE}


# ----------------------------------------------------------------------------- Experiment 3: Wo messen?

def design_experiment() -> dict:
    """Teil 1: Brute Force über alle Teilmengen von 16 Kandidaten gegen Greedy, Austausch, gleichmäßig, Zufall und den schlechtesten Entwurf; Teil 2: alle n Orte als Kandidaten (kein Brute Force)."""
    n = C.DEFAULT_N
    a, s, p = world(n, C.DEFAULT_W)
    cand = model.candidates(n)
    rows = []
    for noise in C.DESIGN_NOISE:
        design = model.Design(a, p, noise_sigma(n, C.DEFAULT_W, noise))
        for m in C.DESIGN_MS:
            subs, tr, ld = model.all_subsets(design, cand, m)
            ia, id_ = int(np.argmin(tr)), int(np.argmin(ld))
            opt_a, opt_d = list(subs[ia]), list(subs[id_])
            eq = model.equispaced(cand, m)
            g_a, g_d = model.greedy(design, cand, m, "A"), model.greedy(design, cand, m, "D")
            ex_a = model.exchange(design, cand, eq, "A")
            ex_d = model.exchange(design, cand, eq, "D")
            rnd = [design.trace(model.random_sites(cand, m, C.SEED_BASE + 31000 + k)) for k in range(C.RANDOM_DRAWS)]
            rows.append({"noise": noise, "m": m, "opt_a": float(tr[ia]), "opt_a_sites": opt_a, "opt_d": float(ld[id_]), "opt_d_sites": opt_d, "greedy_a": design.trace(g_a), "greedy_d": design.logdet(g_d),
                         "exchange_a": ex_a[1], "exchange_a_moves": ex_a[2], "exchange_d": ex_d[1], "equi_a": design.trace(eq), "equi_d": design.logdet(eq), "random_a": float(np.mean(rnd)),
                         "worst_a": float(tr.max()), "count": len(subs)})
    wide = []
    design = model.Design(a, p, noise_sigma(n, C.DEFAULT_W, 1e-2))
    allc = list(range(n))
    for m in C.WIDE_MS:
        g = model.greedy(design, allc, m, "A")
        eq = model.equispaced(allc, m)
        wide.append({"m": m, "greedy": design.trace(g), "exchange_greedy": model.exchange(design, allc, g, "A")[1], "equi": design.trace(eq), "exchange_equi": model.exchange(design, allc, eq, "A")[1]})
    return {"rows": rows, "wide": wide, "n_cand": len(cand), "n": n}


# ----------------------------------------------------------------------------- Experiment 4: optimal im Modell, nicht in der Welt

def prior_phantom_experiment() -> dict:
    """Alle Teilmengen der Größe PRIOR_M aus den Kandidaten, Rauschen PRIOR_NOISE: Rangkorrelation von Kriterium und wirklichem Fehler, einmal mit dem Phantom (PHANTOM_REPS ehrliche
    Datensätze) und einmal mit Prior-Ziehungen als Wahrheit (PRIOR_REPS Ziehungen); dazu das Orakel: bei Prior-Ziehungen ist der mittlere quadratische Fehler gleich tr Gamma."""
    n, m = C.DEFAULT_N, C.PRIOR_M
    a, s, p = world(n, C.DEFAULT_W)
    sigma = noise_sigma(n, C.DEFAULT_W, C.PRIOR_NOISE)
    design = model.Design(a, p, sigma)
    cand = model.candidates(n)
    subs, tr, ld = model.all_subsets(design, cand, m)
    x, clean, _, _ = instance(n, C.DEFAULT_W, C.PRIOR_NOISE, "phantom", 0)
    chol = np.linalg.cholesky(p)
    eps_ph = SplitMix64(C.SEED_BASE + 77).normal(C.PHANTOM_REPS * n).reshape(C.PHANTOM_REPS, n) * sigma
    rng = SplitMix64(C.SEED_BASE + 9)
    z = rng.normal(C.PRIOR_REPS * n).reshape(C.PRIOR_REPS, n) @ chol.T
    eps_pr = rng.normal(C.PRIOR_REPS * n).reshape(C.PRIOR_REPS, n) * sigma
    err_ph, err_pr = np.empty(len(subs)), np.empty(len(subs))
    for k, sub in enumerate(subs):
        ix = list(sub)
        gain, _ = design.posterior(ix)
        est = (clean[ix][None, :] + eps_ph[:, ix]) @ gain.T
        err_ph[k] = float(np.sqrt(np.mean(np.sum((est - x[None, :]) ** 2, axis=1))) / np.linalg.norm(x))
        est = (z @ a[ix].T + eps_pr[:, ix]) @ gain.T
        err_pr[k] = float(np.mean(np.sum((est - z) ** 2, axis=1)))
    ia, id_ = int(np.argmin(tr)), int(np.argmin(ld))
    eq = tuple(model.equispaced(cand, m))
    zo = SplitMix64(C.SEED_BASE + 5).normal(C.ORACLE_DRAWS * n).reshape(C.ORACLE_DRAWS, n) @ chol.T
    eo = SplitMix64(C.SEED_BASE + 6).normal(C.ORACLE_DRAWS * n).reshape(C.ORACLE_DRAWS, n) * sigma
    oracle = []
    for name, sub in (("A-Optimum", subs[ia]), ("gleichmäßig", eq), ("schlechtester", subs[int(np.argmax(tr))])):
        ix = list(sub)
        gain, _ = design.posterior(ix)
        mse = float(np.mean(np.sum(((zo @ a[ix].T + eo[:, ix]) @ gain.T - zo) ** 2, axis=1)))
        oracle.append({"name": name, "sites": list(sub), "mse": mse, "trace": design.trace(ix)})
    best = int(np.argmin(err_ph))
    return {"m": m, "count": len(subs), "tr": [float(v) for v in tr], "err_phantom": [float(v) for v in err_ph], "err_prior": [float(v) for v in err_pr],
            "spearman_phantom_a": spearman(tr, err_ph), "spearman_phantom_d": spearman(ld, err_ph), "spearman_prior_a": spearman(tr, err_pr),
            "a_opt": list(subs[ia]), "d_opt": list(subs[id_]), "a_opt_err": float(err_ph[ia]), "d_opt_err": float(err_ph[id_]), "rank_a_phantom": rank_of(err_ph[ia], err_ph),
            "rank_d_phantom": rank_of(err_ph[id_], err_ph), "rank_a_prior": rank_of(err_pr[ia], err_pr), "best": list(subs[best]), "best_err": float(err_ph[best]),
            "median_err": float(np.median(err_ph)), "worst_err": float(err_ph.max()), "equi_err": float(err_ph[subs.index(eq)]), "oracle": oracle}


# ----------------------------------------------------------------------------- Verdikte: (Art, Text)

def gap_text(gap: float, crit: str) -> str:
    """Abstand zur Referenz: A relativ in Prozent, D als Faktor der Determinante."""
    return pct(gap) if crit == "A" else f"Determinante ×{de(math.exp(gap), 2)}"


def verdict_instance(a: Analysis) -> tuple[str, str]:
    st = a.settings
    ok = a.gap <= (C.GAP_OK if st.crit == "A" else math.log1p(C.GAP_OK))
    lead = (f"{C.DESIGN_SHORT[st.design]}, {a.m} Messorte {sites_text(a.sites)}: tr Γ = {de(a.trace, 3)}, log det Γ = {de(a.logdet, 2)}; {C.CRITERION_SHORT[st.crit]}-Kriterium {gap_text(a.gap, st.crit)} "
            f"gegen die Referenz ({a.ref_kind}: {sites_text(a.ref_sites)}). Bestimmt sind {a.directions} von {st.n} Richtungen (Nullraum {a.nullity}), die Halbwertsbreite der Auflösung beträgt "
            f"{width_text(a.fwhm_center)} Zellen in der Mitte.")
    if st.truth == "phantom":
        lead += f" Fehler für das Phantom {err_pct(a.err)} (das Modell erwartet {err_pct(a.expected_err)})."
    else:
        lead += f" Fehler für die Prior-Ziehung {err_pct(a.err)} (das Modell erwartet {err_pct(a.expected_err)})."
    if ok:
        return "success", f"{lead} Der Entwurf liegt am Optimum (höchstens 3 % darüber)."
    over = "Das A-Kriterium (Spur der Posterior-Kovarianz) liegt um mehr als 3 % über" if st.crit == "A" else "Die Determinante der Posterior-Kovarianz liegt um mehr als das 1,03-Fache über"
    return "warning", f"{lead} Zu beachten: {over} dem Optimum."


def verdict_resolution(res: dict) -> tuple[str, str]:
    tik, bayes = res["tik"], res["bayes"]
    ratios = [r["ratio"] for r in res["spikes"] if r["ratio"] is not None]
    return "info", (f"Die Halbwertsbreite der Auflösungsmatrix wächst bei Tikhonov mit λ von {de(tik[0]['fwhm'], 2)} auf {de(tik[-1]['fwhm'], 2)} Zellen, ihre Spur (effektive Freiheitsgrade) fällt von "
                    f"{de(tik[0]['trace'], 1)} auf {de(tik[-1]['trace'], 1)}. Bayessch ist die Spur {de(bayes[0]['trace'], 1)} / {de(bayes[1]['trace'], 1)} / {de(bayes[2]['trace'], 1)} bei Rauschen "
                    f"{noise_label(bayes[0]['noise'])} / {noise_label(bayes[1]['noise'])} / {noise_label(bayes[2]['noise'])}: die Varianzreduktion aus Stück 8. Zwei Spitzen werden ab dem "
                    f"{de(min(ratios), 1)}- bis {de(max(ratios), 1)}-Fachen der Halbwertsbreite getrennt.")


def verdict_nullspace(res: dict) -> tuple[str, str]:
    rows = {r["m"]: r for r in res["rows"]}
    return "info", (f"Bei {rows[4]['m']} / {rows[12]['m']} / {rows[24]['m']} gleichmäßigen Messorten sind {rows[4]['directions']} / {rows[12]['directions']} / {rows[24]['directions']} Richtungen bestimmt "
                    f"und der Nullraum hat {rows[4]['nullity']} / {rows[12]['nullity']} / {rows[24]['nullity']} Dimensionen; die Halbwertsbreite fällt von {de(rows[4]['fwhm'], 1)} auf "
                    f"{de(rows[12]['fwhm'], 1)} und {de(rows[24]['fwhm'], 1)} Zellen. Bei allen {res['n']} Orten sind es nur {rows[48]['directions']} Richtungen: dort begrenzt das Rauschen, nicht der Rang.")


def verdict_design(res: dict) -> tuple[str, str]:
    rows = {(r["noise"], r["m"]): r for r in res["rows"]}
    gaps = [rows[(1e-2, m)]["greedy_a"] / rows[(1e-2, m)]["opt_a"] - 1.0 for m in C.DESIGN_MS]
    eq = [rows[(1e-2, m)]["equi_a"] / rows[(1e-2, m)]["opt_a"] - 1.0 for m in C.DESIGN_MS]
    rnd = [rows[(1e-2, m)]["random_a"] / rows[(1e-2, m)]["opt_a"] - 1.0 for m in C.DESIGN_MS]
    return "warning", (f"Bei Rauschen 1 % liegt Greedy (A-Kriterium) um {de(100 * min(gaps), 1)} bis {de(100 * max(gaps), 1)} % über dem Brute-Force-Optimum (m = 2 bis 8), gleichmäßige Orte um "
                       f"{de(100 * min(eq), 1)} bis {de(100 * max(eq), 1)} %, Zufallsentwürfe im Mittel um {de(100 * min(rnd), 0)} bis {de(100 * max(rnd), 0)} %; das Austausch-Verfahren trifft das Optimum "
                       f"in {sum(abs(r['exchange_a'] - r['opt_a']) <= 1e-9 * r['opt_a'] for r in res['rows'])} von {len(res['rows'])} Fällen.")


def verdict_prior(res: dict) -> tuple[str, str]:
    o = {r["name"]: r for r in res["oracle"]}["A-Optimum"]
    return "warning", (f"Bei Prior-Ziehungen als Wahrheit ist der mittlere quadratische Fehler gleich tr Γ (Verhältnis {de(o['mse'] / o['trace'], 2)} beim A-Optimum), die Rangkorrelation von Kriterium und Fehler "
                       f"beträgt {de(res['spearman_prior_a'], 2)} und das A-Optimum liegt auf Rang {res['rank_a_prior']} von {res['count']}. Beim Phantom ist die Rangkorrelation "
                       f"{de(res['spearman_phantom_a'], 2)}: das A-Optimum liegt auf Rang {res['rank_a_phantom']} mit {err_pct(res['a_opt_err'])} Fehler, der beste Entwurf hat {err_pct(res['best_err'])}.")
