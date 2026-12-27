"""Auflösung und Messorte: Wo soll man messen? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Elftes Stück der Linie Inverse Probleme und Regularisierung. Auf der Welt aus Stück 1 bis 8 (Phantom, Gauß-Unschärfe, exponentieller Prior) wird gefragt, was ein Datensatz überhaupt
bestimmen kann (Auflösungsmatrix, Nullraum, bestimmte Richtungen) und wo man messen sollte (A- und D-optimaler Entwurf, Greedy, Austausch, Brute Force als Orakel).
Kern: vpl_model.py, Generator: inverse_generator.py (wortgleich in allen Repos der Linie).

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

import vpl_constants as C
from vpl_evaluation import (
    Settings,
    analyse,
    de,
    design_experiment,
    err_pct,
    gap_text,
    noise_label,
    nullspace_experiment,
    pct,
    prior_phantom_experiment,
    resolution_experiment,
    sci,
    sites_text,
    verdict_design,
    verdict_instance,
    verdict_nullspace,
    verdict_prior,
    verdict_resolution,
    width_text,
)
from vpl_pdf_export import build_pdf
from vpl_presets import (
    apply_preset,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sync_query_params,
)
from vpl_visualization import (
    build_design_chart,
    build_design_exp_chart,
    build_nullspace_chart,
    build_prior_scatter_chart,
    build_recon_chart,
    build_resolution_chart,
    build_resolution_exp_chart,
    build_spike_chart,
    build_table,
    build_width_chart,
    style_table,
)

st.set_page_config(page_title="Auflösung und Messorte – Sebastian Hanisch", layout="wide")

SPINNER = "Experiment rechnet über feste Zufallsströme …"


@st.cache_data(show_spinner=False)
def _analysis(settings):
    return analyse(settings)


@st.cache_data(show_spinner=SPINNER)
def _resolution():
    return resolution_experiment()


@st.cache_data(show_spinner=SPINNER)
def _nullspace():
    return nullspace_experiment()


@st.cache_data(show_spinner=SPINNER)
def _design():
    return design_experiment()


@st.cache_data(show_spinner=SPINNER)
def _prior():
    return prior_phantom_experiment()


def verdict(kind_text):
    kind, text = kind_text
    getattr(st, kind)(text)


st.title("📍 Auflösung und Messorte: Wo soll man messen?")
st.markdown(
    """
**Die Auflösung gehört dem Entwurf, nicht dem Verfahren, und „optimal“ gilt nur im Modell.** Dies ist das elfte Stück der Linie **Inverse Probleme und Regularisierung** und baut auf **Abgeschnittene SVD**,
**Bayes-Sicht: MAP** und **Posterior-Sampling** auf: dieselbe Welt (Phantom, Gauß-Unschärfe, exponentieller Prior), aber statt aller Gitterpunkte gibt es nur **m Messorte**. Die Fragen sind, **was die Daten
bestimmen** (Auflösungsmatrix, Nullraum, bestimmte Richtungen), **wo man messen sollte** (A- und D-optimaler Entwurf; Greedy, Austausch und Brute Force) und **ob ein im Modell optimaler Entwurf auch für
die Welt optimal ist**. Die Welt ist simuliert; die Wahrheit ist bekannt und dient nur als Maßstab.

Weiter unten: vier Experimente (**🔬**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("Wie man Messorte beurteilt", expanded=True):
    st.markdown(
        r"""
1. **Entwurf.** Ein Entwurf $S$ ist eine Menge von $m$ Messorten (Zeilen von $A$); die Daten sind $b_S = A_S x + e$.
2. **Unsicherheit.** Der Posterior hat die Kovarianz $\Gamma_S = (P^{-1} + A_S^\top A_S/\sigma^2)^{-1}$. **A-optimal** minimiert die Spur $\operatorname{tr}\Gamma_S$ (mittlere Varianz), **D-optimal** die Log-Determinante $\log\det\Gamma_S$ (Volumen).
3. **Auflösung.** Das Posterior-Mittel ist eine lineare Abbildung der Wahrheit, $R = G_S A_S$; die Spalten von $R$ sind Punktantworten, ihre **Halbwertsbreite** ist die Auflösung, ihre **Spur** die Zahl der effektiven Freiheitsgrade.
4. **Nullraum.** $m$ Messorte bestimmen höchstens $m$ Richtungen; der Rest (der Nullraum von $A_S$) bleibt beim Prior.
5. **Verfahren.** *Gleichmäßig*, *zufällig*, *Greedy* (Ort für Ort das beste Kriterium), *Austausch* (Orte tauschen, bis nichts besser wird) und als Orakel *Brute Force* über alle Teilmengen einer kleinen Kandidatenmenge.
        """
    )

st.caption("🎯 Schnellstart – ein Beispielszenario laden:")
cols = st.columns(len(C.PRESETS))
for col, name in zip(cols, C.PRESETS):
    with col:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    st.header("⚙️ Einstellungen")
    st.markdown("**Welt und Messung**")
    truth = st.selectbox("Welche Wahrheit?", C.TRUTHS, key="truth_select", format_func=lambda v: C.TRUTH_LABELS[v],
                         help="Phantom: die Welt der Linie. Prior-Ziehung: das Modell stimmt, der Fehler muss dem Kriterium entsprechen.")
    n = st.slider("Gitterpunkte n", *bounds("n_slider"), step=C.N_STEP, key="n_slider", help="Wie viele Unbekannte; jeder dritte Punkt ist Kandidat für einen Messort.")
    w = st.slider("Breite der Unschärfe w", *bounds("w_slider"), step=C.W_STEP, key="w_slider", format="%.3f", help="Breite des Gauß-Kerns als Anteil der Länge 1. Je breiter, desto gröber die Auflösung.")
    noise = st.select_slider("Rauschen (relativ)", options=C.NOISE_CHOICES, key="noise_select", format_func=noise_label,
                             help="Standardabweichung des weißen Rauschens relativ zum Effektivwert der exakten Daten.")
    st.markdown("**Entwurf**")
    m = st.select_slider("Zahl der Messorte m", options=C.M_CHOICES, key="m_select", help="Wie viele der Kandidaten gemessen werden (höchstens so viele wie Kandidaten).")
    design = st.selectbox("Welcher Entwurf?", C.DESIGNS, key="design_select", format_func=lambda v: C.DESIGN_LABELS[v],
                          help="Greedy und Austausch optimieren das gewählte Kriterium; gleichmäßig und zufällig sind Vergleichsentwürfe.")
    crit = st.selectbox("Welches Kriterium?", C.CRITERIA, key="crit_select", format_func=lambda v: C.CRITERION_LABELS[v],
                        help="A: mittlere Varianz des Posteriors. D: Volumen des Posteriors. Das Urteil vergleicht mit dem Optimum für dieses Kriterium.")
    lam = st.select_slider("Tikhonov-λ der Vergleichs-Auflösung", options=C.LAM_CHOICES, key="lam_select", format_func=lambda v: sci(v, 1),
                           help="Parameter der gestrichelten Vergleichskurve: Auflösung der Tikhonov-Lösung bei allen Orten (Stück 2).")
    seed = st.number_input("Zufalls-Seed des Rauschens und der Zufallsentwürfe", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neu würfeln", width="stretch", on_click=randomize_seed)

sync_query_params({"n_slider": int(n), "w_slider": round(float(w), 3), "noise_select": float(noise), "m_select": int(m), "design_select": design, "crit_select": crit,
                   "lam_select": float(lam), "truth_select": truth, "seed_input": int(seed)})

settings = Settings(int(n), round(float(w), 3), float(noise), int(m), design, crit, float(lam), truth, int(seed))
a = _analysis(settings)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
if a.m < settings.m:
    st.info(f"Bei n = {settings.n} gibt es nur {len(a.cand)} Kandidaten; der Entwurf nutzt {a.m} Messorte.")
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{C.CRITERION_SHORT[crit]}-Kriterium", de(a.value, 3) if crit == "A" else de(a.value, 2), delta=f"{gap_text(a.gap, crit)} gegen {a.ref_kind}", delta_color="off",
          help="A: Spur der Posterior-Kovarianz tr Γ; D: log det Γ. Kleiner ist besser; die Referenz ist das Optimum (Brute Force bei höchstens 20.000 Teilmengen, sonst Austausch).")
c2.metric("Bestimmte Richtungen", f"{a.directions} von {settings.n}", delta=f"Nullraum {a.nullity}", delta_color="off",
          help="Richtungen, die die Daten stärker bestimmen als der Prior (Eigenwert über 1); höchstens so viele wie Messorte.")
c3.metric("Halbwertsbreite der Auflösung", f"{width_text(a.fwhm_center)} Zellen", delta=f"Rand: {width_text(a.fwhm_edge)}", delta_color="off",
          help="Breite der Punktantwort in der Mitte (Zellbreite 1/n), Bayessche Auflösung des Entwurfs.")
c4.metric("Fehler des Posterior-Mittels", err_pct(a.err), delta=f"Modell erwartet {err_pct(a.expected_err)}", delta_color="off",
          help="Abstand zur Wahrheit relativ zur Signalnorm; erwartet ist √tr Γ relativ zur Signalnorm (das Modell). Beim Phantom weichen beide ab, bei Prior-Ziehungen nicht im Mittel.")
st.caption(f"Messorte {sites_text(a.sites)}; Referenz ({a.ref_kind}) {sites_text(a.ref_sites)}; gleichmäßig {de(a.equi_value, 3 if crit == 'A' else 2)}, Zufall im Mittel {de(a.random_mean, 3 if crit == 'A' else 2)} "
           f"({C.CRITERION_SHORT[crit]}-Kriterium); Auflösung Tikhonov bei allen Orten (λ = {sci(settings.lam, 1)}): {width_text(a.tik_fwhm)} Zellen, Spur {de(a.tik_trace, 1)}; Spur der Bayes-Auflösung {de(a.trace_r, 1)}.")

tab_des, tab_res, tab_rec, tab_tab = st.tabs(["Messorte und Unsicherheit", "Auflösung", "Rekonstruktion", "Tabelle"])
with tab_des:
    st.plotly_chart(build_design_chart(a), width="stretch", key="design_chart")
    st.caption("Blau die Standardabweichung des Posteriors, grau gestrichelt die des Priors; rote Kreuze die Messorte, schwarze Kreise die Referenz. Wo gemessen wird, fällt die Unsicherheit, dazwischen steigt sie wieder.")
with tab_res:
    st.plotly_chart(build_resolution_chart(a), width="stretch", key="resolution_chart")
    st.caption("Antwort der Rekonstruktion auf eine Punktquelle in der Mitte und nahe dem Rand; die Halbwertsbreite steht in der Legende. Gestrichelt zum Vergleich die Tikhonov-Lösung bei allen Orten.")
with tab_rec:
    st.plotly_chart(build_recon_chart(a), width="stretch", key="recon_chart")
    st.caption("Grün die Wahrheit, blau das Posterior-Mittel aus den Daten an den Messorten (rote Kreuze) mit ±2 sd. Die Achse ist fest.")
with tab_tab:
    st.dataframe(style_table(build_table(a)), hide_index=True, width="stretch", height=min(40 + 35 * min(settings.n, 40), 560))
    st.caption("Die ersten Punkte der Instanz.")

if st.button("📄 PDF der aktuellen Instanz erstellen", key="pdf_make"):
    st.session_state["pdf_made"] = (settings, build_pdf(a))
made = st.session_state.get("pdf_made")
if made and made[0] == settings:
    st.download_button("⬇️ PDF herunterladen", data=made[1], file_name="aufloesung-messorte.pdf", mime="application/pdf", key="pdf_download")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Ist der Entwurf gut?")
verdict(verdict_instance(a))
st.caption("Das Urteil vergleicht das gewählte Kriterium mit dem Optimum und nennt, was die Daten bestimmen; der Fehler beim Phantom ist kein Teil des Urteils, denn das Kriterium gilt nur unter dem Prior.")

st.markdown("---")

# --- Experimente ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wie fein löst die Auflösungsmatrix?")
res1 = _resolution()
st.caption(f"n = {res1['n']}, alle Gitterpunkte als Messorte, w = 0,03. Links: Halbwertsbreite der Tikhonov-Auflösung über λ, dazu die Bayesschen Breiten je Rauschstufe. Rechts: kleinster Abstand d50, "
           f"bei dem zwei gleich hohe Spitzen in der Hälfte von {C.SPIKE_REPS} Wiederholungen getrennt werden (Tikhonov mit dem je Wiederholung besten λ).")
ce1, ce2 = st.columns(2)
with ce1:
    st.plotly_chart(build_resolution_exp_chart(res1), width="stretch", key="resolution_exp_chart")
with ce2:
    st.plotly_chart(build_spike_chart(res1), width="stretch", key="spike_chart")
verdict(verdict_resolution(res1))
st.dataframe([{"λ": sci(r["lam"], 1), "Halbwertsbreite Mitte": de(r["fwhm"], 2), "Rand": width_text(r["fwhm_edge"]), "Spur": de(r["trace"], 1), "Diagonale Mitte": de(r["diag"], 2), "Zeilensumme Mitte": de(r["rowsum"], 3)}
              for r in res1["tik"]], hide_index=True, width="stretch")
st.dataframe([{"Rauschen": noise_label(r["noise"]), "Halbwertsbreite Mitte": de(r["fwhm"], 2), "Rand": width_text(r["fwhm_edge"]), "Spur": de(r["trace"], 1), "Σ λ/(1+λ)": de(r["sum_lam"], 1),
               "bestimmte Richtungen": r["directions"]} for r in res1["bayes"]], hide_index=True, width="stretch")
st.dataframe([{"w": de(r["w"], 2), "Rauschen": noise_label(r["noise"]), "d50 (Zellen)": "–" if r["d50"] is None else r["d50"], "Halbwertsbreite bei d50": "–" if r["fwhm_d50"] is None else de(r["fwhm_d50"], 2),
               "d50 / Halbwertsbreite": "–" if r["ratio"] is None else de(r["ratio"], 2)} for r in res1["spikes"]], hide_index=True, width="stretch", height=360)
st.caption("Die Spur der Bayesschen Auflösungsmatrix ist die Varianzreduktion aus Stück 8 (Σ λ/(1+λ)), ihre Halbwertsbreite die Breite der Punktantwort. Zwei Spitzen werden etwa ab dem Anderthalbfachen der "
           "Halbwertsbreite getrennt; die Prüfung ist durch das Gitter auf ganze Zellen begrenzt.")

st.subheader("🔬 Experiment 2: Nullraum und bestimmte Richtungen")
res2 = _nullspace()
st.caption(f"Bayessche Auflösung bei m gleichmäßigen Messorten über alle {res2['n']} Gitterpunkte, Rauschen {noise_label(res2['noise'])}.")
cn1, cn2 = st.columns(2)
with cn1:
    st.plotly_chart(build_nullspace_chart(res2), width="stretch", key="nullspace_chart")
with cn2:
    st.plotly_chart(build_width_chart(res2), width="stretch", key="width_chart")
verdict(verdict_nullspace(res2))
st.dataframe([{"Messorte m": r["m"], "Rang": r["rank"], "Nullraum": r["nullity"], "Spur der Auflösung": de(r["trace"], 1), "Halbwertsbreite Mitte": de(r["fwhm"], 2), "bestimmte Richtungen": r["directions"],
               "kleinster / größter Singulärwert": sci(r["smin_ratio"], 1)} for r in res2["rows"]], hide_index=True, width="stretch")
st.caption("Jeder Messort bestimmt bei kleinem Rauschen genau eine Richtung, der Rest des Raums bleibt beim Prior. Bei allen Orten ist die Matrix zwar vollen Rangs, aber ihr kleinster Singulärwert ist so klein, "
           "dass das Rauschen die feinsten Richtungen verdeckt: bestimmt sind dann nur 30.")

st.subheader("🔬 Experiment 3: Wo messen?")
res3 = _design()
st.caption(f"Brute Force über alle Teilmengen von {res3['n_cand']} Kandidaten (jeder dritte Punkt), A- und D-Kriterium, Greedy, Austausch aus dem gleichmäßigen Start, gleichmäßig und Zufall "
           f"(Mittel über {C.RANDOM_DRAWS} Entwürfe); Rauschen 1 %. Unten: alle {res3['n']} Orte als Kandidaten (kein Brute Force).")
st.plotly_chart(build_design_exp_chart(res3), width="stretch", key="design_exp_chart")
verdict(verdict_design(res3))
st.dataframe([{"Rauschen": noise_label(r["noise"]), "m": r["m"], "Teilmengen": f"{r['count']:,}".replace(",", "."), "A-Optimum": de(r["opt_a"], 3), "Orte": sites_text(r["opt_a_sites"]),
               "Greedy": pct(r["greedy_a"] / r["opt_a"] - 1.0), "Austausch": pct(r["exchange_a"] / r["opt_a"] - 1.0), "gleichmäßig": pct(r["equi_a"] / r["opt_a"] - 1.0),
               "Zufall (Mittel)": pct(r["random_a"] / r["opt_a"] - 1.0), "schlechtester": pct(r["worst_a"] / r["opt_a"] - 1.0), "D-Optimum (log det)": de(r["opt_d"], 2),
               "Greedy-D (Abstand)": de(r["greedy_d"] - r["opt_d"], 2)} for r in res3["rows"]], hide_index=True, width="stretch", height=420)
st.dataframe([{"m": r["m"], "Greedy": de(r["greedy"], 3), "Austausch aus Greedy": de(r["exchange_greedy"], 3), "gleichmäßig": de(r["equi"], 3), "Austausch aus gleichmäßig": de(r["exchange_equi"], 3)}
              for r in res3["wide"]], hide_index=True, width="stretch")
st.caption("Greedy ist beim A-Kriterium kein gutes Verfahren: Es liegt um mehrere Prozent über dem Optimum, ab fünf Orten über dem gleichmäßigen Entwurf. Das Austausch-Verfahren findet in allen Fällen das Optimum; "
           "bei allen 48 Kandidaten erreichen Greedy- und gleichmäßiger Start denselben Wert (unten). Die Optima hängen kaum vom Rauschen ab: bei wenigen Messorten ist der Posterior vor allem Prior.")

st.subheader("🔬 Experiment 4: Optimal im Modell, nicht in der Welt")
res4 = _prior()
st.caption(f"Alle {res4['count']:,} Teilmengen mit m = {res4['m']} Messorten aus 16 Kandidaten, Rauschen 1 %: links der Fehler bei {C.PHANTOM_REPS} ehrlichen Datensätzen des Phantoms, rechts bei {C.PRIOR_REPS} "
           "Prior-Ziehungen als Wahrheit.".replace(",", "."))
cp1, cp2 = st.columns(2)
with cp1:
    st.plotly_chart(build_prior_scatter_chart(res4, "phantom"), width="stretch", key="prior_phantom_chart")
with cp2:
    st.plotly_chart(build_prior_scatter_chart(res4, "prior"), width="stretch", key="prior_prior_chart")
verdict(verdict_prior(res4))
st.dataframe([{"Entwurf": r["name"], "Orte": sites_text(r["sites"]), "tr Γ": de(r["trace"], 3), "mittlerer quadratischer Fehler (5.000 Prior-Ziehungen)": de(r["mse"], 3), "Verhältnis": de(r["mse"] / r["trace"], 3)}
              for r in res4["oracle"]], hide_index=True, width="stretch")
st.dataframe([{"Frage": "Rangkorrelation Kriterium gegen Fehler, Phantom (A / D)", "Wert": f"{de(res4['spearman_phantom_a'], 2)} / {de(res4['spearman_phantom_d'], 2)}"},
              {"Frage": "Rangkorrelation Kriterium gegen Fehler, Prior-Ziehungen (A)", "Wert": de(res4["spearman_prior_a"], 2)},
              {"Frage": "A-Optimum: Rang unter allen Entwürfen, Phantom / Prior-Ziehungen", "Wert": f"{res4['rank_a_phantom']} / {res4['rank_a_prior']}"},
              {"Frage": "Fehler beim Phantom: A-Optimum / D-Optimum / gleichmäßig", "Wert": f"{err_pct(res4['a_opt_err'])} / {err_pct(res4['d_opt_err'])} / {err_pct(res4['equi_err'])}"},
              {"Frage": "Fehler beim Phantom: bester Entwurf / Median / schlechtester", "Wert": f"{err_pct(res4['best_err'])} / {err_pct(res4['median_err'])} / {err_pct(res4['worst_err'])}"},
              {"Frage": "Bester Entwurf beim Phantom", "Wert": sites_text(res4["best"])}], hide_index=True, width="stretch")
st.caption("Bei Prior-Ziehungen ist der mittlere Fehler gleich tr Γ (Orakel) und das Kriterium sortiert die Entwürfe fast richtig (dass die Rangkorrelation hier unter 1 liegt, kommt aus den nur 40 Ziehungen: mit 1.000 wäre sie 0,99). Das Phantom ist keine Prior-Ziehung: dort sagt das Kriterium über die Güte eines Entwurfs "
           "so gut wie nichts, und ein Entwurf nahe den Hügeln und dem Kasten schneidet viel besser ab. Optimal im Modell heißt optimal im Mittel über die Wahrheiten, die das Modell für möglich hält.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
rows3 = {(r["noise"], r["m"]): r for r in res3["rows"]}
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Wahrheit ist eine Prior-Ziehung** | Beim Phantom ist die Rangkorrelation von Kriterium und Fehler {de(res4['spearman_phantom_a'], 2)} statt {de(res4['spearman_prior_a'], 2)}; das A-Optimum liegt auf Rang {res4['rank_a_phantom']} von {res4['count']:,}. | Stück 16 (Verfahrensvergleich) |
| **Greedy genügt** | Beim A-Kriterium liegt es bei m = 5 um {de(100 * (rows3[(1e-2, 5)]['greedy_a'] / rows3[(1e-2, 5)]['opt_a'] - 1.0), 1)} % über dem Optimum. | Austausch (Experiment 3) |
| **Das Rauschen bestimmt die Anordnung** | Die Optima ändern sich zwischen 0,1 % und 10 % Rauschen kaum; es ändert die Zahl der bestimmten Richtungen, nicht die Güte der Anordnung. | – |
| **Punktproben mit gleichem unabhängigem Rauschen** | Mittelnde Messfenster, korreliertes Rauschen und Kosten je Messort sind nicht modelliert. | – |
| **Ein Prior, ein Operator** | Exponentieller Prior (ℓ = 0,12), Gauß-Unschärfe der Breite w, eine Dimension; die Zahlen gelten für dieses Beispiel. | – |
| **Alle Messorte vorab** | Sequentielle Planung (nach der ersten Messung neu entscheiden) ist nicht gebaut. | – |
| **Brute Force ist klein** | Das Orakel gilt für höchstens 20.000 Teilmengen (bei 16 Kandidaten für jede Zahl m, bei mehr Kandidaten je nach m); darüber ist die Referenz das Austausch-Verfahren. | – |
""".replace("12,870", "12.870")
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Modell.** $b_S = A_S x + e$, $e \sim \mathcal N(0, \sigma^2 I)$ an den Messorten $S$ (Zeilen von $A$), Prior $x \sim \mathcal N(0, P)$ mit $P = \tau^2 C$, $C_{ij} = e^{-|s_i - s_j|/\ell}$ (Stück 8).

**Posterior.** $\Gamma_S = P - P A_S^\top (A_S P A_S^\top + \sigma^2 I)^{-1} A_S P = (P^{-1} + A_S^\top A_S/\sigma^2)^{-1}$, Mittel $G_S b_S$ mit $G_S = P A_S^\top (A_S P A_S^\top + \sigma^2 I)^{-1}$.
Mit $K = A P A^\top$ und $M = A P^2 A^\top$ gilt $\operatorname{tr}\Gamma_S = \operatorname{tr}P - \operatorname{tr}\bigl((K_{SS} + \sigma^2 I)^{-1} M_{SS}\bigr)$ und $\log\det\Gamma_S = \log\det P - \log\det(I + K_{SS}/\sigma^2)$:
beide brauchen nur $m \times m$-Matrizen.

**Auflösung.** Das Posterior-Mittel ist $\hat x = G_S A_S x + G_S e$; $R = G_S A_S$ ist die Auflösungsmatrix, ihre Spalten sind Punktantworten. Bei Tikhonov (alle Orte) ist $R = (A^\top A + \lambda^2 I)^{-1}A^\top A = V\,\mathrm{diag}\bigl(s_i^2/(s_i^2+\lambda^2)\bigr)V^\top$.
Die Spur von $R$ ist $\sum_i \lambda_i/(1+\lambda_i)$ mit den Eigenwerten $\lambda_i$ von $A_S P A_S^\top/\sigma^2$ (Varianzreduktion, Stück 8); $\lambda_i > 1$ heißt, die Daten bestimmen die Richtung stärker als der Prior.

**Nullraum.** Bei $m < n$ Messorten hat $A_S$ den Nullraum der Dimension $n - m$; dort bleibt der Posterior gleich dem Prior.

**Optimalität.** *A-optimal:* minimiere $\operatorname{tr}\Gamma_S$; *D-optimal:* minimiere $\log\det\Gamma_S$. Bei einer Prior-Ziehung als Wahrheit ist der mittlere quadratische Fehler des Posterior-Mittels gleich $\operatorname{tr}\Gamma_S$.
*Greedy:* füge je Schritt den Ort mit dem kleinsten Kriterium hinzu. *Austausch (in Anlehnung an Fedorov 1972):* tausche einen Ort gegen einen anderen, wenn das Kriterium fällt, bis kein Tausch hilft; jeder verbessernde Tausch wird sofort übernommen, ohne Neustarts.

**Literatur.** Das Beispiel ist erfunden, die Zahlen hier sind gemessen, nicht der Literatur entnommen. Gelesen (in Auszügen): A- und D-optimaler Entwurf und das Greedy-Vorgehen für inverse Probleme bei A. Alexanderian (Übersicht, arXiv 2005.12998, die Abschnitte zu den Kriterien und zum Greedy-Vorgehen);
die Greedy-Garantie von 1 − 1/e für monotone submodulare Funktionen (Nemhauser, Wolsey und Fisher 1978) nach Theorem 4 bei Krause, Singh und Guestrin (JMLR 2008); dass das Bayessche A-Kriterium im Allgemeinen nicht submodular ist, nach Bian u. a. (ICML 2017, der Abschnitt zur Versuchsplanung);
das Austausch-Verfahren von Fedorov nach der Dokumentation des R-Pakets AlgDesign (Wheeler). Nicht gelesen: G. Backus und F. Gilbert (1968, Auflösung und Mittelungskerne), F. Pukelsheim (2006) und die Originale von Nemhauser u. a. und Fedorov.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Inverse Probleme: vom Rauschen zur Verfahrenswahl](https://sebastianhanisch.net/konzepte-inverse-probleme.html)."
)
