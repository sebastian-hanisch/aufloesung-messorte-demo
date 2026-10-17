"""PDF-Export der aktuellen Instanz (fpdf2). Kernschriften sind latin-1: Umlaute gehen, Pfeile und griechische Buchstaben werden ersetzt."""

from __future__ import annotations

from fpdf import FPDF

import vpl_constants as C
from vpl_evaluation import Analysis, de, err_pct, gap_text, sci, sites_text, width_text

_REPLACE = {"→": "->", "–": "-", "—": "-", "σ": "sigma", "λ": "lambda", "Γ": "Gamma", "×": "x", "τ": "tau", "−": "-", "€": "EUR", "≥": ">=", "·": "*", "⁻": "-", "⁰": "0", "¹": "1",
            "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}
MAX_ROWS = 40


def _s(text) -> str:
    out = str(text)
    for old, new in _REPLACE.items():
        out = out.replace(old, new)
    return out.encode("latin-1", "replace").decode("latin-1")


def build_pdf(a: Analysis) -> bytes:
    s = a.settings
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, _s("Auflösung und Messorte"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, _s(f"Gitterpunkte n = {s.n}, Breite der Unschärfe w = {de(s.w, 3)}, Rauschen {de(100 * s.noise, 4)} % des Effektivwerts, {a.m} Messorte, Entwurf: {C.DESIGN_SHORT[s.design]} "
                            f"({C.CRITERION_SHORT[s.crit]}-Kriterium), Wahrheit: {C.TRUTH_SHORT[s.truth]}, Tikhonov-lambda für den Vergleich {sci(s.lam)}, Seed {s.seed}. Alles simuliert."),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    lines = [
        f"Messorte {sites_text(a.sites)}; tr Gamma = {de(a.trace, 3)}, log det Gamma = {de(a.logdet, 2)}; Referenz ({a.ref_kind}) {sites_text(a.ref_sites)}: Abstand {gap_text(a.gap, s.crit)}.",
        f"Gleichmäßiger Entwurf: Kriterium {de(a.equi_value, 3)}; Zufallsentwürfe im Mittel {de(a.random_mean, 3)} ({C.CRITERION_SHORT[s.crit]}-Kriterium).",
        f"Auflösung (Bayes): Halbwertsbreite Mitte {width_text(a.fwhm_center)} Zellen, am Rand {width_text(a.fwhm_edge)}; Spur {de(a.trace_r, 1)}; bestimmte Richtungen {a.directions} von {s.n}; Nullraum {a.nullity}.",
        f"Tikhonov bei allen Orten (lambda = {sci(s.lam)}): Halbwertsbreite {width_text(a.tik_fwhm)} Zellen, Spur {de(a.tik_trace, 1)}.",
        f"Fehler des Posterior-Mittels gegen die Wahrheit {err_pct(a.err)}; vom Modell erwartet {err_pct(a.expected_err)}; wahres Rauschen sigma = {sci(a.sigma)}.",
    ]
    for line in lines:
        pdf.multi_cell(0, 5, _s(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    head, widths = ["Punkt", "Ort s", "Wahrheit x", "Posterior-Mittel", "Posterior-sd", "Messort"], [16, 26, 32, 40, 36, 26]
    pdf.set_font("Helvetica", "B", 9)
    for h, w in zip(head, widths):
        pdf.cell(w, 6, _s(h), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for i in range(min(s.n, MAX_ROWS)):
        row = [f"{i + 1}", de(a.s[i], 3), de(a.x[i], 3), de(a.est[i], 3), de(a.post_sd[i], 3), "ja" if i in a.sites else ""]
        for v, w in zip(row, widths):
            pdf.cell(w, 5.5, _s(v), border=1)
        pdf.ln()
    if s.n > MAX_ROWS:
        pdf.ln(1)
        pdf.cell(0, 5, _s(f"... {s.n - MAX_ROWS} weitere Zeilen nicht gezeigt."), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4, _s("Auflösungsmatrix, Nullraum und Versuchsplanung für Inverse Probleme. Quelle: aufloesung-messorte-demo, Sebastian Hanisch."), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
