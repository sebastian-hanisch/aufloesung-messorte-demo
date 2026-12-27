# Auflösung und Messorte: Wo soll man messen? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-aufloesung-messplan-demo.streamlit.app/)**

Elftes Stück der Linie **Inverse Probleme und Regularisierung** in der „Konzepte“-Reihe im Portfolio von [Sebastian Hanisch](https://sebastianhanisch.net) (Operations Research und Machine Learning). Es baut auf [ensemble-kalman-inversion-demo](https://github.com/sebastian-hanisch/ensemble-kalman-inversion-demo), [posterior-sampling-demo](https://github.com/sebastian-hanisch/posterior-sampling-demo), [bayes-map-demo](https://github.com/sebastian-hanisch/bayes-map-demo), [tsvd-demo](https://github.com/sebastian-hanisch/tsvd-demo) und [schlecht-gestellt-demo](https://github.com/sebastian-hanisch/schlecht-gestellt-demo) auf und nutzt dieselbe Welt: ein Phantom aus zwei Hügeln und einem Kasten, gemessen mit einer Gauß-Unschärfe und weißem Rauschen. Die Wahrheit ist bekannt, weil das Phantom selbst die Wahrheit ist; sie dient hier nur als Maßstab.

## Kernfrage

Was bestimmen die Daten überhaupt (**Auflösungsmatrix**, **Nullraum**, bestimmte Richtungen), und wo sollte man messen, wenn man nur *m* Messorte hat (**A- und D-optimaler Entwurf**, Greedy, Austausch, Brute Force als Orakel)? Und gilt ein im Modell optimaler Entwurf auch für die Welt?

## Modell

Generator `inverse_generator.py`, wortgleich in allen Stücken der Linie (Phantom, Gitter, Operator, Rauschen):

- **Daten:** b_S = A_S x + e an den Messorten S (Zeilen von A, also Punktproben der unscharfen Funktion), e ~ N(0, σ² I). Standardinstanz n = 48, w = 0,03, Rauschen 1 % des Effektivwerts. Kandidaten für Messorte sind jeder dritte Gitterpunkt (1, 4, …, 46: 16 Punkte).
- **Prior:** exponentieller Kern (ℓ = 0,12, τ = 0,5) wie in Stück 8.
- **Posterior:** Γ_S = (P⁻¹ + A_Sᵀ A_S/σ²)⁻¹. A-Kriterium tr Γ_S, D-Kriterium log det Γ_S, beide über m × m-Matrizen (Datenraumformel und Determinanten-Lemma), in der Informationsform gegengeprüft.
- **Auflösung:** Posterior-Mittel = G_S b_S, Auflösungsmatrix R = G_S A_S; Halbwertsbreite der Punktantwort (in Zellen der Breite 1/48), Spur (effektive Freiheitsgrade), bestimmte Richtungen (Eigenwerte von A_S P A_Sᵀ/σ² über 1). Zum Vergleich die Tikhonov-Auflösung bei allen Orten.
- **Entwürfe:** gleichmäßig, zufällig, **Greedy** (Ort für Ort das beste Kriterium), **Austausch** (Orte tauschen, bis nichts besser wird) und **Brute Force** über alle C(16, m) Teilmengen als Orakel.

Alles ist erfunden; die Wahrheit ist das simulierte Phantom oder eine Prior-Ziehung.

## Methodik

- **Referenz** in der App: das Brute-Force-Optimum, wenn es höchstens 20.000 Teilmengen gibt, sonst der Austausch aus gleichmäßigem Start. Verdikt: höchstens 3 % über dem Optimum (A: Spur, D: Determinante).
- **Gleichstände:** der Operator und der Prior sind symmetrisch zur Mitte, daher gibt es gleich gute Entwürfe (zum Beispiel Ort 22 oder 25); die Tests prüfen den **Wert**, nicht die Orte.
- **Experimente** laufen über feste Zufallsströme (SplitMix64); nie ein einzelner Seed. Zufallsentwürfe: Mittel über 200 Entwürfe.

## Befunde (gemessen, keine Behauptungen)

Standardinstanz (n = 48, w = 0,03), Rauschen 1 %, wenn nicht anders genannt. Jede Zahl steht in `tests/test_claims.py` oder `tests/test_presets.py`.

| Frage | Befund | Test |
|---|---|---|
| Wie fein löst die Auflösungsmatrix (Experiment 1, alle 48 Orte)? | Tikhonov λ = 10⁻⁴ / 10⁻³ / 10⁻² / 10⁻¹ / 1: Halbwertsbreite **1,05 / 1,26 / 1,68 / 2,50 / 4,20** Zellen, Spur (effektive Freiheitsgrade) **46,2 / 40,1 / 32,7 / 22,6 / 5,7**. Bayes bei Rauschen 10 / 1 / 0,1 %: Breite 2,71 / 1,88 / 1,36, Spur **20,9 / 30,3 / 37,8 = Σ λ/(1+λ)** (die Varianzreduktion aus Stück 8), bestimmte Richtungen 21 / 30 / 38. | `test_resolution_numbers` |
| Wann werden zwei Spitzen getrennt (40 Wiederholungen, Tal unter 0,9)? | Kleinster getrennter Abstand d50 bei w = 0,02 / 0,03 / 0,04 / 0,05 und Rauschen 10 / 1 / 0,1 %: 2 / 2 / 2, 3 / 2 / 2, 4 / 3 / 3, 5 / 4 / 3 Zellen; das **1,3- bis 2,0-Fache** der Halbwertsbreite der Auflösungsmatrix (Mittel 1,6). | `test_spike_numbers` |
| Was bestimmen m Messorte (Experiment 2, gleichmäßig über alle Orte)? | m = 4 / 6 / 8 / 12 / 16 / 24 / 48: Rang m, **Nullraum 44 / 42 / 40 / 36 / 32 / 24 / 0**, bestimmte Richtungen **4 / 6 / 8 / 12 / 16 / 24 / 30**, Halbwertsbreite **10,1 / 8,8 / 7,3 / 5,2 / 3,6 / 2,7 / 1,9** Zellen. Jeder Messort bestimmt eine Richtung; bei allen 48 Orten begrenzt das Rauschen (30), nicht der Rang. | `test_nullspace_numbers` |
| Wo messen (Experiment 3, Brute Force über C(16, m), A-Kriterium)? | m = 2 / 3 / 4 / 5 / 6 / 8: A-Optimum tr Γ 8,45 / 6,87 / 5,57 / 4,57 / 3,86 / 2,80 (m = 5: Orte 4, 13, 22 oder 25, 34, 43). **Greedy** liegt um 0,7 / 0,0 / 5,3 / **8,2** / 4,4 / 5,4 % darüber, **gleichmäßig** um 12,4 / 12,5 / 10,0 / 7,6 / 2,5 / 1,9 %, **Zufall** (Mittel) um 5,5 / 12 / 18 / 25 / 28 / 32 %, der schlechteste Entwurf bei m = 5 um mehr als das 1,7-Fache. Ab m = 5 ist gleichmäßig besser als Greedy. | `test_design_numbers` |
| Findet das Austausch-Verfahren das Optimum? | Aus gleichmäßigem Start in **18 von 18** Fällen (A und D, m = 2 bis 8, drei Rauschstufen), mit 2 bis 14 Tauschen (A-Kriterium). Bei allen 48 Kandidaten (kein Brute Force) erreichen Greedy- und gleichmäßiger Start denselben Wert: m = 6 / 8 / 12: tr Γ 3,76 / 2,74 / 1,70 (Greedy 4,04 / 2,88 / 1,76). | `test_design_numbers`, `test_wide_candidate_numbers` |
| Hängt das Optimum vom Rauschen ab? | Kaum: A-Optimum bei m = 5 tr Γ 4,61 / 4,57 / 4,57 bei Rauschen 10 / 1 / 0,1 %. Bei wenigen Messorten ist der Posterior vor allem Prior. | `test_design_numbers` |
| Ist das Kriterium ein Maß für den Fehler (Experiment 4, alle 4.368 Entwürfe für m = 5)? | **Prior-Ziehungen als Wahrheit:** mittlerer quadratischer Fehler gleich tr Γ (Verhältnis 1,00 bis 1,01, 5.000 Ziehungen), Rangkorrelation von Kriterium und Fehler **0,85**, A-Optimum auf Rang 29 (hier nur 40 Ziehungen; mit 1.000 Ziehungen wären es 0,99 und Rang 5). **Phantom:** Rangkorrelation **0,05** (A und D), A-Optimum auf Rang 995 mit **58,8 %** Fehler (D-Optimum 57,8 %: derselbe Entwurf gespiegelt, der Unterschied kommt vom nicht symmetrischen Phantom; gleichmäßig 61,6 %), bester Entwurf (Orte 10, 13, 22, 25, 40) **40,5 %**, Median 67,7 %, schlechtester 98,2 %. | `test_prior_phantom_numbers` |
| Einzelstichproben (Presets) | **Standard** (Austausch, A, m = 5): tr Γ 4,566 am Optimum, Fehler für das Phantom 58,7 % (das Modell erwartet 82,2 %). **Gleichmäßig** +7,6 %, **Greedy** +8,2 %, **Zufall** (Seed 2) +25,4 %. **Drei Messorte:** Nullraum 45, Halbwertsbreite 10,0 Zellen. **Prior-Ziehung:** Fehler 67,1 % gegen erwartete 74,7 %. **w = 0,05, Rauschen 10 %, acht gleichmäßige Orte:** Halbwertsbreite 9,8 Zellen (bei w = 0,03 und 1 % Rauschen 7,5), Spur 7,9 von 8. | `test_preset_numbers` |
| Mini-Instanz von Hand | 3 × 3-Matrix, Prior I, σ = 0,1: ein Messort tr Γ = 2,021277 (Orte 1 und 3) gegen 2,028571 (Ort 2), log det Γ = −log 47 gegen −log 35; zwei Messorte {1, 3}: Determinante 1768, tr Γ = 1862/1768 = 1,053167; {1, 2}: Determinante 556, tr Γ = 638/556; Tikhonov-Auflösung bei λ = 0,1: R₁₁ = 0,894135, R₂₂ = 0,663366, Spur 2,451637 (gleich der Bayes-Auflösung mit Prior I und σ = 0,1). | `tests/test_model.py` |

## Befunde und Korrekturen gegenüber dem Plan

- **Greedy ist beim A-Kriterium kein gutes Verfahren.** Die Gliederung nannte Greedy mit Brute Force als Orakel; die Messung zeigt bei m = 4 bis 8 eine Lücke von 4 bis 8 % und ab fünf Orten einen schlechteren Wert als gleichmäßige Orte. Erst das Austausch-Verfahren findet das Optimum.
- **„Wo messen?“ hängt kaum vom Rauschen ab.** Bei m ≪ n bestimmt die Spur von Γ die unbeobachtete Mehrheit der Richtungen; das Rauschen ändert die **Zahl** bestimmter Richtungen (Experiment 1), nicht die Güte der Anordnung.
- **Das Kriterium misst Unsicherheit unter dem Prior, nicht den Fehler für eine Wahrheit.** Bei Prior-Ziehungen ist der erwartete quadratische Fehler gleich tr Γ; gemessen über 40 Ziehungen ist die Rangkorrelation 0,85 (über 1.000: 0,99), beim Phantom 0,05. Das ist die Linie zu Stück 7 („im Modell kalibriert“) und zu Stück 16.
- **A- und D-Optimum sind nur bei wenigen Orten verschieden.** Bei m = 2 bis 4 wählen sie verschiedene Orte (m = 3, Rauschen 1 %: 7, 22, 37 gegen 4, 22, 43; der D-optimale Entwurf hat 3,2 % mehr tr Γ); bei m = 5, 6 und 8 ist es derselbe Entwurf (bis auf die Spiegelung).
- **Gleichstände durch Spiegelsymmetrie.** Operator und Prior sind symmetrisch; der Tausch eines Ortes gegen sein Spiegelbild ändert das Kriterium nicht, und die Orte eines Optimums sind nur bis auf die Spiegelung bestimmt (die Vormessung und die Tests vergleichen Werte).

## Ehrliche Grenzen

| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Wahrheit ist eine Prior-Ziehung** | Beim Phantom ist die Rangkorrelation von Kriterium und Fehler 0,05 statt 0,85; das A-Optimum liegt auf Rang 995 von 4.368. | Stück 16 (Verfahrensvergleich) |
| **Greedy genügt** | Beim A-Kriterium liegt es bei m = 5 um 8,2 % über dem Optimum. | Austausch (Experiment 3) |
| **Das Rauschen bestimmt die Anordnung** | Die Optima ändern sich zwischen 0,1 % und 10 % Rauschen kaum. | – |
| **Punktproben mit gleichem unabhängigem Rauschen** | Mittelnde Messfenster, korreliertes Rauschen und Kosten je Messort sind nicht modelliert. | – |
| **Ein Prior, ein Operator** | Exponentieller Prior (ℓ = 0,12), Gauß-Unschärfe der Breite w, eine Dimension; die Zahlen gelten für dieses Beispiel. | – |
| **Alle Messorte vorab** | Sequentielle Planung (nach der ersten Messung neu entscheiden) ist nicht gebaut. | – |
| **Brute Force ist klein** | Das Orakel gilt für höchstens 20.000 Teilmengen (bei 16 Kandidaten für jede Zahl m, bei mehr Kandidaten je nach m); darüber ist die Referenz das Austausch-Verfahren. | – |

Die Zahlen gelten für diese erfundene Welt und zeigen nichts über echte Messungen.

## Bezug zu den Nachbarn im Portfolio

- [tsvd-demo](https://github.com/sebastian-hanisch/tsvd-demo): Stück 3; die Komponentenzahl k* dort entspricht hier der Zahl bestimmter Richtungen je Entwurf.
- [bayes-map-demo](https://github.com/sebastian-hanisch/bayes-map-demo) und [posterior-sampling-demo](https://github.com/sebastian-hanisch/posterior-sampling-demo): Stück 7 und 8; der Posterior Γ und die Identifikation (bestimmte Richtungen) sind das Handwerkszeug, die Spur der Auflösungsmatrix ist die Varianzreduktion.
- [bayes-opt-demo](https://github.com/sebastian-hanisch/bayes-opt-demo): nur namensgleich; dort wird eine Funktion minimiert, hier wird das Wissen über eine Funktion maximiert.
- [ensemble-kalman-inversion-demo](https://github.com/sebastian-hanisch/ensemble-kalman-inversion-demo): Stück 10; die Zahl bestimmter Richtungen ist die Größe, die das Ensemble dort übersteigen muss.

## Tests

Mini-Instanz von Hand (3 × 3: Kriterien für einen und zwei Messorte, Posterior, Gleichspaltung der Tikhonov- und Bayes-Auflösung, Halbwertsbreite, bestimmte Richtungen, Zwei-Spitzen-Prüfung, gleichmäßige und zufällige Orte, Greedy, Austausch und Brute Force, Toleranz bei Gleichständen), Orakel (Kriterien gegen die Informationsform, Brute Force gegen direkte Auswertung, Greedy nie besser als das Optimum, Austausch erreicht es, mittlerer Fehler gleich tr Γ bei Prior-Ziehungen, Auflösungsmatrix gegen die SVD und gegen Bayes mit weißem Prior, Spur gleich Σ λ/(1+λ), Halbwertsbreite einer Gaußkurve, Nullraum bleibt Prior, Monotonie, Submodularität des D-Gewinns auf Stichproben, Spiegelsymmetrie), Generator, Auswertung, jede README-Zahl in `test_claims.py`, AppTest (Presets, Regler-Grenzen, jeder Entwurf, jedes Kriterium und jede Wahrheit, PDF, Permalink), Footer, Presets und Laufzeit-Importe.

```bash
python -m pytest tests -q
```

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-Oberfläche |
| `inverse_generator.py` | gemeinsamer Generator der Linie (SplitMix64, Phantom, Gitter, Operator) |
| `vpl_model.py` | Kriterien, Entwürfe (gleichmäßig, zufällig, Greedy, Austausch, Brute Force), Auflösung, Halbwertsbreite, Zwei-Spitzen-Prüfung |
| `vpl_evaluation.py` | Welt, Instanz, Analyse, Experimente, Verdikte |
| `vpl_visualization.py`, `vpl_pdf_export.py` | Figuren, PDF |
| `vpl_constants.py`, `vpl_presets.py` | Regler, Presets, Permalink |
| `tests/` | Mini-Instanz, Orakel, Claims, App |

## Bewusst nicht umgesetzt

- **E-optimaler und G-optimaler Entwurf:** A und D genügen für die Aussage.
- **Eigene Messorte per Auswahl:** nicht gebaut; die App vergleicht vier Verfahren und die Referenz.
- **Sequentielle Versuchsplanung und Kosten je Messort:** ein Entwurf, alle Orte vorab, gleiche Kosten.
- **Mittelnde Messfenster und korreliertes Rauschen:** Punktproben mit unabhängigem Rauschen.
- **Nichtlineare Informationsmaße (Fisher-Information mit der Jacobi-Matrix aus Stück 9):** nur Verweis.
- **Praxisdaten:** nicht gebaut; alle Zahlen sind erzeugt.

## Lokal ausführen

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit Cloud: Python 3.12.

Gebaut mit Streamlit, Plotly, numpy, pandas und fpdf2.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Inverse Probleme: vom Rauschen zur Verfahrenswahl](https://sebastianhanisch.net/konzepte-inverse-probleme.html).
