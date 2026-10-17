"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """3 x 3-Matrix aus Stück 1 bis 10 (symmetrisch, Zeilensumme 1, Eigenwerte 1, 0,5, 0,1 zu den Vektoren (1,1,1), (1,0,-1), (1,-2,1)), jede Zeile ein möglicher Messort, Prior N(0, I),
    sigma = 0,1. Handrechnung. Ein Messort i: Gamma_i = I - a_i^T a_i / (|a_i|² + sigma²) mit |a_1|² = |a_3|² = 0,46 und |a_2|² = 0,34: tr Gamma = 3 - 0,46/0,47 = 2,021277 (Orte 1 und 3),
    3 - 0,34/0,35 = 2,028571 (Ort 2); log det Gamma = -log 47 = -3,850148 (Orte 1 und 3), -log 35 = -3,555348 (Ort 2). Zwei Messorte {1, 3}: Gamma^-1 = I + A_S^T A_S / sigma² =
    [[38, 21, 12], [21, 19, 21], [12, 21, 38]] mit Determinante 1768 und Adjunkten-Diagonale 281, 1300, 281: tr Gamma = 1862/1768 = 1,053166, log det Gamma = -log 1768 = -7,477604;
    {1, 2}: Determinante 556, Diagonale 61, 281, 296: tr Gamma = 638/556 = 1,147482, log det = -log 556 = -6,320768 (und {2, 3} gleich durch Spiegelsymmetrie). Auflösung (Tikhonov lambda = 0,1
    gleich Bayes mit Prior I und sigma = 0,1): Faktoren 0,990099 / 0,961538 / 0,5, R_11 = 0,894135, R_22 = 0,663366, Spur 2,451637."""
    a = np.array([[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.3, 0.6]])
    x = np.array([1.0, 2.0, 1.0])
    b = np.array([1.3, 1.4, 1.3])
    return a, x, b


@pytest.fixture
def mini_design(mini):
    import vpl_model as m

    return m.Design(mini[0], np.eye(3), 0.1)
