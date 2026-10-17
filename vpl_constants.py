"""Konstanten: Regler-Grenzen, feste Annahmen, Experimente, Farben und Presets."""

# Regler. Rechenaufwand: eine Instanz rechnet die Kriterien über m x m-Matrizen (Datenraumformeln), Brute Force nur bei höchstens BRUTE_MAX Teilmengen; die Experimente nutzen feste Ströme.
N_MIN, N_MAX, N_STEP, DEFAULT_N = 24, 96, 12, 48                 # Vielfache von 12: jeder CAND_STEP-te Punkt ist Kandidat
W_MIN, W_MAX, W_STEP, DEFAULT_W = 0.02, 0.05, 0.005, 0.03        # Breite der Unschärfe (Anteil der Länge 1)
NOISE_CHOICES = (1e-3, 1e-2, 1e-1)                               # Rauschen relativ zum Effektivwert der exakten Daten
DEFAULT_NOISE = 1e-2
M_CHOICES = (2, 3, 4, 5, 6, 8, 12)                               # Zahl der Messorte
DEFAULT_M = 5
DESIGNS = ("equi", "random", "greedy", "exchange")
DESIGN_LABELS = {"equi": "Gleichmäßig über die Kandidaten", "random": "Zufällig", "greedy": "Greedy (Messort für Messort hinzufügen)",
                 "exchange": "Austausch (Messorte tauschen, bis nichts besser wird)"}
DESIGN_SHORT = {"equi": "gleichmäßig", "random": "Zufall", "greedy": "Greedy", "exchange": "Austausch"}
DEFAULT_DESIGN = "exchange"
CRITERIA = ("A", "D")
CRITERION_LABELS = {"A": "A-optimal (Spur der Posterior-Kovarianz)", "D": "D-optimal (Log-Determinante der Posterior-Kovarianz)"}
CRITERION_SHORT = {"A": "A", "D": "D"}
DEFAULT_CRITERION = "A"
LAM_CHOICES = (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)    # Tikhonov-Parameter für die Vergleichs-Auflösung (alle Orte)
DEFAULT_LAM = 1e-2
TRUTHS = ("phantom", "prior")
TRUTH_LABELS = {"phantom": "Phantom (zwei Hügel und ein Kasten)", "prior": "Ziehung aus dem Prior (das Modell stimmt)"}
TRUTH_SHORT = {"phantom": "Phantom", "prior": "Prior-Ziehung"}
SEED_MAX, DEFAULT_SEED = 999999, 11

# feste Modellannahmen
PRIOR_TAU, PRIOR_ELL = 0.5, 0.12                                 # exponentieller Prior wie in Stück 8
CAND_STEP, CAND_OFFSET = 3, 1                                    # Kandidaten: jeder dritte Gitterpunkt, beginnend bei 1
BRUTE_MAX = 20000                                                # Brute Force nur bis zu dieser Zahl von Teilmengen
RANDOM_DRAWS = 200                                               # Zufallsentwürfe für den Mittelwert
EXCHANGE_TOL = 1e-12                                             # relative Verbesserung, ab der ein Tausch zählt (Gleichstände durch Spiegelsymmetrie)
TIE_TOL = 1e-9                                                   # relative Toleranz, innerhalb derer zwei Werte als gleich gelten (der erste in Reihenfolge gewinnt)
TWO_SPIKE_LEVEL = 0.9                                            # Tal unter diesem Anteil des kleineren Gipfels: getrennt
TWO_SPIKE_MIN_PEAK = 0.3                                         # der kleinere Gipfel höher als dieser Anteil des Maximums
Z_BAND = 2.0
SHOW_RANGE = (-1.5, 2.5)

# Verdikt-Schwellen
GAP_OK = 0.03                                                    # Kriterium höchstens 3 % über dem Optimum (beziehungsweise Austauschwert)

# Experimente: feste Ströme (Seeds aus SEED_BASE), nie ein einzelner Seed als Befund.
SEED_BASE = 990000
RES_LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)                         # Experiment 1, Teil 1
RES_NOISE = (1e-1, 1e-2, 1e-3)
SPIKE_WS = (0.02, 0.03, 0.04, 0.05)                              # Experiment 1, Teil 2
SPIKE_MAX_D, SPIKE_REPS = 12, 40
SPIKE_LAMS = tuple(10.0 ** (-4.0 + 4.0 * k / 24.0) for k in range(25))
NULL_MS, NULL_NOISE = (4, 6, 8, 12, 16, 24, 48), 1e-2            # Experiment 2
DESIGN_MS, DESIGN_NOISE = (2, 3, 4, 5, 6, 8), (1e-1, 1e-2, 1e-3)   # Experiment 3
WIDE_MS = (6, 8, 12)                                             # Experiment 3, Teil 2: alle Orte als Kandidaten
PRIOR_M, PHANTOM_REPS, PRIOR_REPS, ORACLE_DRAWS, PRIOR_NOISE = 5, 40, 40, 5000, 1e-2   # Experiment 4

COLOR_TRUTH = "#2F6B65"
COLOR_POST = "#4c78a8"
COLOR_BAND = "rgba(76, 120, 168, 0.18)"
COLOR_PRIOR = "#8a8a8a"
COLOR_GREY = "#8a8a8a"
COLOR_SITES = "#c0392b"
COLOR_REF = "#222222"
COLOR_TIK = "#D68A2E"
COLOR_DESIGN = {"greedy": "#c0392b", "equi": "#D68A2E", "random": "#8a8a8a", "exchange": "#2F6B65"}

_BASE = {"n": DEFAULT_N, "w": DEFAULT_W, "noise": DEFAULT_NOISE, "m": DEFAULT_M, "design": "exchange", "crit": "A", "lam": DEFAULT_LAM, "truth": "phantom", "seed": DEFAULT_SEED}
PRESETS = {
    "Standard": dict(_BASE),
    "Gleichmäßig": dict(_BASE, design="equi"),
    "Greedy": dict(_BASE, design="greedy"),
    "Zufällig": dict(_BASE, design="random", seed=2),
    "Wenige Messorte": dict(_BASE, m=3),
    "Prior-Ziehung als Wahrheit": dict(_BASE, truth="prior"),
    "Breite Unschärfe, viel Rauschen": dict(_BASE, w=0.05, noise=1e-1, m=8, design="equi"),
}
PRESET_HELP = {
    "Standard": "Fünf Messorte aus 16 Kandidaten, A-optimal per Austausch: das Kriterium liegt auf dem Brute-Force-Optimum.",
    "Gleichmäßig": "Dieselben fünf Messorte gleichmäßig verteilt: nur wenige Prozent über dem Optimum, aber nicht darauf.",
    "Greedy": "Greedy wählt Messort für Messort und liegt mehrere Prozent über dem Optimum; das Austausch-Verfahren findet es.",
    "Zufällig": "Ein Zufallsentwurf aus fünf Orten liegt hier um ein Viertel über dem Optimum (im Mittel über 200 Entwürfe ebenfalls um ein Viertel).",
    "Wenige Messorte": "Drei Messorte: nur drei Richtungen sind bestimmt, die Auflösung ist grob, der Nullraum groß.",
    "Prior-Ziehung als Wahrheit": "Stimmt das Modell (die Wahrheit ist eine Prior-Ziehung), ist der Fehler so groß wie das Kriterium sagt; beim Phantom nicht.",
    "Breite Unschärfe, viel Rauschen": "Breite Unschärfe (w = 0,05) und 10 % Rauschen bei acht gleichmäßigen Orten: die Halbwertsbreite der Auflösung wächst auf 9,8 Zellen (bei w = 0,03 und 1 % Rauschen 7,5), die Spur fällt auf 7,9 von 8.",
}
