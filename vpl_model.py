"""Kern: Posterior-Kovarianz für Messorte (A- und D-Kriterium über m x m-Matrizen), Entwürfe (gleichmäßig, zufällig, Greedy, Austausch, Brute Force), Auflösungsmatrizen
(Tikhonov und Bayes), Halbwertsbreite und die Zahl bestimmter Richtungen. Nur numpy, kein Streamlit.

Jede Funktion ist eine kleine, einzeln prüfbare Einheit (DEMO-PLAYBOOK §1b): `tests/test_model.py` rechnet sie an der 3 x 3-Mini-Instanz von Hand und
`tests/test_oracle_vpl.py` gegen die Informationsform, Brute Force, die Prior-Ziehungen (mittlerer Fehler gleich tr Gamma) und eine Gaußkurve bekannter Breite.

Modell: Daten b_S = A_S x + e an den Messorten S (Zeilen von A), e ~ N(0, sigma^2 I), Prior x ~ N(0, P) mit P = tau^2 C + 1e-10 I (exponentieller Kern aus Stück 8).
Posterior-Kovarianz Gamma_S = P - P A_S^T (A_S P A_S^T + sigma^2 I)^-1 A_S P = (P^-1 + A_S^T A_S / sigma^2)^-1. Über K = A P A^T und M = A P^2 A^T gilt für S:
    tr Gamma_S = tr P - tr((K_SS + sigma^2 I)^-1 M_SS),    log det Gamma_S = log det P - log det(I + K_SS / sigma^2)
(Determinanten-Lemma): beide brauchen nur m x m-Matrizen.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

import vpl_constants as C
from inverse_generator import SplitMix64


# ----------------------------------------------------------------------------- Prior und Kandidaten

def exp_kernel(s: np.ndarray, ell: float) -> np.ndarray:
    """Korrelationsmatrix exp(-|s_i - s_j| / ell) (Stück 8)."""
    s = np.asarray(s, dtype=float)
    return np.exp(-np.abs(s[:, None] - s[None, :]) / ell)


def prior_cov(s: np.ndarray) -> np.ndarray:
    """Prior-Kovarianz tau^2 C + 1e-10 I (der Zuschlag hält die Cholesky-Zerlegung stabil)."""
    return C.PRIOR_TAU ** 2 * exp_kernel(s, C.PRIOR_ELL) + 1e-10 * np.eye(len(s))


def candidates(n: int) -> list:
    """Kandidaten für Messorte: jeder CAND_STEP-te Gitterpunkt ab CAND_OFFSET (bei n = 48: 1, 4, ..., 46, also 16 Punkte, symmetrisch zur Mitte)."""
    return list(range(C.CAND_OFFSET, n, C.CAND_STEP))


# ----------------------------------------------------------------------------- Kriterien

class Design:
    """Vorberechnung für einen Operator `a` (Zeilen = mögliche Messorte), Prior-Kovarianz `p` und Rauschen `sigma`."""

    def __init__(self, a: np.ndarray, p: np.ndarray, sigma: float):
        self.a = np.asarray(a, dtype=float)
        self.p = np.asarray(p, dtype=float)
        self.sigma = float(sigma)
        self.k = self.a @ self.p @ self.a.T
        self.m2 = self.a @ self.p @ self.p @ self.a.T
        self.trace_p = float(np.trace(self.p))
        self.logdet_p = float(np.linalg.slogdet(self.p)[1])

    def trace(self, sites) -> float:
        """A-Kriterium: tr Gamma_S."""
        ix = list(sites)
        ks = self.k[np.ix_(ix, ix)] + self.sigma ** 2 * np.eye(len(ix))
        return self.trace_p - float(np.trace(np.linalg.solve(ks, self.m2[np.ix_(ix, ix)])))

    def logdet(self, sites) -> float:
        """D-Kriterium: log det Gamma_S."""
        ix = list(sites)
        return self.logdet_p - float(np.linalg.slogdet(np.eye(len(ix)) + self.k[np.ix_(ix, ix)] / self.sigma ** 2)[1])

    def value(self, sites, crit: str) -> float:
        return self.trace(sites) if crit == "A" else self.logdet(sites)

    def posterior(self, sites):
        """(Gain G (n, m), Kovarianz Gamma_S (n, n)): Posterior-Mittel = G b_S."""
        ix = list(sites)
        a_s = self.a[ix]
        gain = self.p @ a_s.T @ np.linalg.inv(a_s @ self.p @ a_s.T + self.sigma ** 2 * np.eye(len(ix)))
        cov = self.p - gain @ a_s @ self.p
        return gain, 0.5 * (cov + cov.T)


def _better(v: float, best: float, tol: float) -> bool:
    """v ist um mehr als die relative Toleranz kleiner als best (Gleichstände zählen nicht)."""
    return v < best - tol * max(abs(best), 1.0)


# ----------------------------------------------------------------------------- Entwürfe

def equispaced(cand: list, m: int) -> list:
    """m Orte gleichmäßig über die (geordneten) Kandidaten: die Kandidaten an den gerundeten Positionen linspace(0, len - 1, m)."""
    return sorted({cand[int(round(k))] for k in np.linspace(0, len(cand) - 1, m)}) if m > 1 else [cand[(len(cand) - 1) // 2]]


def random_sites(cand: list, m: int, seed: int) -> list:
    """m verschiedene zufällige Kandidaten (Rangordnung gleichverteilter Werte aus dem Strom)."""
    order = np.argsort(SplitMix64(seed).uniform(len(cand)))
    return sorted(cand[int(i)] for i in order[:m])


def greedy(design: Design, cand: list, m: int, crit: str) -> list:
    """Messort für Messort hinzufügen: je Schritt der Kandidat mit dem kleinsten Kriterium (bei Gleichstand der erste in der Reihenfolge der Kandidaten); gibt die Orte in der Reihenfolge
    der Wahl zurück."""
    chosen = []
    for _ in range(m):
        best, best_c = math.inf, None
        for c in cand:
            if c in chosen:
                continue
            v = design.value(chosen + [c], crit)
            if best_c is None or _better(v, best, C.TIE_TOL):
                best, best_c = v, c
        chosen.append(best_c)
    return chosen


def exchange(design: Design, cand: list, start: list, crit: str):
    """Austausch (in Anlehnung an Fedorov 1972): jeweils einen Ort gegen einen noch nicht gewählten Kandidaten tauschen, wenn das Kriterium um mehr als EXCHANGE_TOL (relativ) fällt, bis kein Tausch hilft.
    Gibt (sortierte Orte, Wert, Zahl der Tausche) zurück."""
    cur = list(start)
    best = design.value(cur, crit)
    moves = 0
    improved = True
    while improved:
        improved = False
        for i in range(len(cur)):
            for c in cand:
                if c in cur:
                    continue
                trial = cur[:i] + [c] + cur[i + 1:]
                v = design.value(trial, crit)
                if _better(v, best, C.EXCHANGE_TOL):
                    cur, best, improved = trial, v, True
                    moves += 1
    return sorted(cur), best, moves


def brute_force(design: Design, cand: list, m: int, crit: str):
    """Optimum über alle Teilmengen der Größe m (in lexikographischer Reihenfolge; bei Gleichstand gewinnt die erste): (Orte, Wert)."""
    best, best_s = math.inf, None
    for sub in itertools.combinations(cand, m):
        v = design.value(sub, crit)
        if best_s is None or _better(v, best, C.TIE_TOL):
            best, best_s = v, sub
    return list(best_s), best


def all_subsets(design: Design, cand: list, m: int):
    """(Teilmengen, tr Gamma, log det Gamma) über alle Teilmengen der Größe m."""
    subs = list(itertools.combinations(cand, m))
    return subs, np.array([design.trace(s) for s in subs]), np.array([design.logdet(s) for s in subs])


def brute_force_count(n_cand: int, m: int) -> int:
    return math.comb(n_cand, m)


# ----------------------------------------------------------------------------- Auflösung

def tikhonov_resolution(a: np.ndarray, lam: float) -> np.ndarray:
    """R = (A^T A + lam^2 I)^-1 A^T A (Stück 2): die Antwort der Rekonstruktion auf Punktquellen."""
    return np.linalg.solve(a.T @ a + lam ** 2 * np.eye(a.shape[1]), a.T @ a)


def bayes_resolution(design: Design, sites) -> np.ndarray:
    """R = G_S A_S: das Posterior-Mittel als lineare Abbildung der Wahrheit (ohne Rauschen)."""
    gain, _ = design.posterior(sites)
    return gain @ design.a[list(sites)]


def fwhm(col: np.ndarray) -> float:
    """Halbwertsbreite einer Spalte (in Zellen) um ihr Maximum, linear interpoliert; nan, wenn die Kurve die halbe Höhe nicht auf beiden Seiten unterschreitet oder das Maximum nicht
    positiv ist."""
    col = np.asarray(col, dtype=float)
    k = int(np.argmax(col))
    h = 0.5 * col[k]
    if h <= 0.0:
        return math.nan
    left = k
    while left > 0 and col[left - 1] > h:
        left -= 1
    if left == 0 and col[0] > h:
        return math.nan
    xl = left - (col[left] - h) / (col[left] - col[left - 1])
    right = k
    while right < len(col) - 1 and col[right + 1] > h:
        right += 1
    if right == len(col) - 1 and col[-1] > h:
        return math.nan
    xr = right + (col[right] - h) / (col[right] - col[right + 1])
    return xr - xl


def identified_directions(design: Design, sites) -> int:
    """Zahl der Richtungen, die die Daten stärker bestimmen als der Prior: Eigenwerte von A_S P A_S^T / sigma^2 über 1 (die von null verschiedenen Eigenwerte stimmen mit denen der
    prior-gewichteten Hesse-Matrix aus Stück 8 überein)."""
    ix = list(sites)
    ev = np.linalg.eigvalsh(design.k[np.ix_(ix, ix)] / design.sigma ** 2)
    return int((ev > 1.0).sum())


def two_spike_resolved(xr: np.ndarray, i0: int, d: int) -> bool:
    """Zwei Gipfel getrennt: in der Umgebung der Spitzen bei i0 und i0 + d gibt es zwei lokale Maxima mit einem Tal unter TWO_SPIKE_LEVEL des kleineren, und der kleinere Gipfel liegt über
    TWO_SPIKE_MIN_PEAK des größten Wertes der Rekonstruktion."""
    seg = xr[max(i0 - 3, 0): i0 + d + 4]
    peaks = [j for j in range(1, len(seg) - 1) if seg[j] > seg[j - 1] and seg[j] >= seg[j + 1]]
    if len(peaks) < 2:
        return False
    top = sorted(peaks, key=lambda j: -seg[j])[:2]
    lo, hi = min(top), max(top)
    small = min(seg[lo], seg[hi])
    return bool(seg[lo: hi + 1].min() < C.TWO_SPIKE_LEVEL * small and small > C.TWO_SPIKE_MIN_PEAK * xr.max())
