"""Plotly-Figuren und die Tabelle der Instanz. Alle Achsen fest (fixedrange), damit Touch-Scrollen nicht am Diagramm hängen bleibt."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import vpl_constants as C
from vpl_evaluation import Analysis, de, noise_label


def _fixed(fig: go.Figure, height: int = 380, **layout) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25), **layout)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def build_table(a: Analysis, rows: int = 40) -> pd.DataFrame:
    k = min(rows, a.settings.n)
    return pd.DataFrame({"Punkt": [f"{i + 1}" for i in range(k)], "Ort s": a.s[:k], "Wahrheit x": a.x[:k], "Posterior-Mittel": a.est[:k], "Posterior-sd": a.post_sd[:k],
                         "Prior-sd": a.prior_sd[:k], "Messort": ["ja" if i in a.sites else "" for i in range(k)]})


def style_table(df: pd.DataFrame):
    return df.style.format({c: (lambda v: de(v, 4)) for c in df.columns if c not in ("Punkt", "Messort")})


def build_design_chart(a: Analysis) -> go.Figure:
    """Posterior-Standardabweichung entlang der Achse gegen den Prior, mit den gewählten Messorten und der Referenz."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a.s, y=a.prior_sd, mode="lines", name="Prior", line=dict(color=C.COLOR_PRIOR, width=2, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=a.s, y=a.post_sd, mode="lines", name="Posterior (gewählte Messorte)", line=dict(color=C.COLOR_POST, width=3), hovertemplate="s %{x:.3f}<br>sd %{y:.3f}<extra></extra>"))
    ymax = float(a.prior_sd.max())
    fig.add_trace(go.Scatter(x=a.s[a.ref_sites], y=[0.04 * ymax] * len(a.ref_sites), mode="markers", name=f"Referenz ({a.ref_kind})", marker=dict(symbol="circle-open", size=14, color=C.COLOR_REF, line=dict(width=2)),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=a.s[a.sites], y=[0.04 * ymax] * len(a.sites), mode="markers", name="Messorte", marker=dict(symbol="x", size=10, color=C.COLOR_SITES, line=dict(width=2)),
                             hovertemplate="Messort s %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="Ort s")
    fig.update_yaxes(title="Standardabweichung", range=[0.0, 1.05 * ymax])
    return _fixed(fig, 360)


def build_resolution_chart(a: Analysis) -> go.Figure:
    """Punktantworten der Bayesschen Auflösungsmatrix in der Mitte und nahe dem Rand; gestrichelt die Tikhonov-Auflösung bei allen Orten."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a.s, y=a.res_center, mode="lines", name=f"Bayes, Mitte (Breite {de(a.fwhm_center, 1) if a.fwhm_center == a.fwhm_center else '–'} Zellen)", line=dict(color=C.COLOR_POST, width=3)))
    fig.add_trace(go.Scatter(x=a.s, y=a.res_edge, mode="lines", name=f"Bayes, nahe dem Rand (Breite {de(a.fwhm_edge, 1) if a.fwhm_edge == a.fwhm_edge else '–'} Zellen)",
                             line=dict(color=C.COLOR_SITES, width=2)))
    fig.add_trace(go.Scatter(x=a.s, y=a.tik_center, mode="lines", name=f"Tikhonov bei allen Orten, Mitte (λ = {a.settings.lam:g})", line=dict(color=C.COLOR_TIK, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=a.s[a.sites], y=[0.0] * len(a.sites), mode="markers", name="Messorte", marker=dict(symbol="x", size=9, color=C.COLOR_SITES, line=dict(width=2)), hoverinfo="skip"))
    fig.update_xaxes(title="Ort s")
    fig.update_yaxes(title="Antwort auf eine Punktquelle", range=[-0.2, 1.1])
    return _fixed(fig, 340)


def build_recon_chart(a: Analysis) -> go.Figure:
    """Wahrheit, Posterior-Mittel mit ±2 sd, die Daten an den Messorten; die Achse ist fest."""
    lo, hi = C.SHOW_RANGE
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a.s, y=a.est + C.Z_BAND * a.post_sd, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=a.s, y=a.est - C.Z_BAND * a.post_sd, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=C.COLOR_BAND, name="Posterior ±2 sd", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=a.s, y=a.x, mode="lines", name="Wahrheit x", line=dict(color=C.COLOR_TRUTH, width=3), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=a.s, y=a.est, mode="lines+markers", name="Posterior-Mittel", line=dict(color=C.COLOR_POST, width=2.5), marker=dict(size=5),
                             hovertemplate="s %{x:.3f}<br>x̂ %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=a.s[a.sites], y=a.data, mode="markers", name="Daten an den Messorten", marker=dict(symbol="x", size=10, color=C.COLOR_SITES, line=dict(width=2)),
                             hovertemplate="Messort s %{x:.3f}<br>Datum %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="Ort s")
    fig.update_yaxes(title="Wert", range=[lo, hi])
    return _fixed(fig, 400)


def build_resolution_exp_chart(res: dict) -> go.Figure:
    """Halbwertsbreite der Tikhonov-Auflösung über λ (Zellen), mit den Bayesschen Breiten je Rauschstufe als Linien."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[r["lam"] for r in res["tik"]], y=[r["fwhm"] for r in res["tik"]], mode="lines+markers", name="Tikhonov, Halbwertsbreite", line=dict(color=C.COLOR_TIK, width=3), marker=dict(size=8)))
    for r, color in zip(res["bayes"], (C.COLOR_SITES, C.COLOR_POST, C.COLOR_TRUTH)):
        fig.add_hline(y=r["fwhm"], line=dict(color=color, width=1.5, dash="dot"), annotation_text=f"Bayes, Rauschen {noise_label(r['noise'])}: {de(r['fwhm'], 2)}", annotation_position="top left")
    fig.update_xaxes(title="Tikhonov-Parameter λ", type="log", exponentformat="power")
    fig.update_yaxes(title="Halbwertsbreite (Zellen)", range=[0.5, 5])
    return _fixed(fig, 340)


def build_spike_chart(res: dict) -> go.Figure:
    """Kleinster getrennter Abstand d50 über die Breite der Unschärfe, je Rauschstufe."""
    fig = go.Figure()
    for noise, color in zip(sorted({r["noise"] for r in res["spikes"]}), (C.COLOR_TRUTH, C.COLOR_POST, C.COLOR_SITES)):
        rows = [r for r in res["spikes"] if r["noise"] == noise]
        fig.add_trace(go.Scatter(x=[r["w"] for r in rows], y=[r["d50"] for r in rows], mode="lines+markers", name=f"Rauschen {noise_label(noise)}", line=dict(color=color, width=3), marker=dict(size=8)))
    fig.update_xaxes(title="Breite der Unschärfe w", tickvals=list(C.SPIKE_WS))
    fig.update_yaxes(title="kleinster getrennter Abstand d50 (Zellen)", range=[0, 6])
    return _fixed(fig, 340)


def build_nullspace_chart(res: dict) -> go.Figure:
    """Bestimmte Richtungen und Spur der Auflösungsmatrix über die Zahl der Messorte, mit der Linie „so viele wie Messorte“."""
    ms = [r["m"] for r in res["rows"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ms, y=ms, mode="lines", name="so viele wie Messorte", line=dict(color=C.COLOR_GREY, dash="dash")))
    fig.add_trace(go.Scatter(x=ms, y=[r["directions"] for r in res["rows"]], mode="lines+markers", name="bestimmte Richtungen", line=dict(color=C.COLOR_POST, width=3), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=ms, y=[r["trace"] for r in res["rows"]], mode="lines+markers", name="Spur der Auflösungsmatrix", line=dict(color=C.COLOR_TIK, width=2), marker=dict(size=6)))
    fig.update_xaxes(title="Zahl der gleichmäßigen Messorte m", tickvals=ms)
    fig.update_yaxes(title="Richtungen beziehungsweise Freiheitsgrade", range=[0, 50])
    return _fixed(fig, 340)


def build_width_chart(res: dict) -> go.Figure:
    """Halbwertsbreite der Bayesschen Auflösung in der Mitte über die Zahl der Messorte."""
    ms = [r["m"] for r in res["rows"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[str(m) for m in ms], y=[r["fwhm"] for r in res["rows"]], marker_color=C.COLOR_POST, text=[de(r["fwhm"], 1) for r in res["rows"]], textposition="outside"))
    fig.update_xaxes(title="Zahl der gleichmäßigen Messorte m", type="category")
    fig.update_yaxes(title="Halbwertsbreite Mitte (Zellen)", range=[0, 12])
    return _fixed(fig, 340, showlegend=False)


def build_design_exp_chart(res: dict) -> go.Figure:
    """Abstand zum Brute-Force-Optimum (A-Kriterium, Rauschen 1 %) je Zahl der Messorte: Greedy, gleichmäßig, Zufall (Mittel) und Austausch."""
    rows = [r for r in res["rows"] if r["noise"] == 1e-2]
    ms = [str(r["m"]) for r in rows]
    fig = go.Figure()
    for key, name, color in (("greedy_a", "Greedy", C.COLOR_DESIGN["greedy"]), ("equi_a", "gleichmäßig", C.COLOR_DESIGN["equi"]), ("random_a", "Zufall (Mittel)", C.COLOR_DESIGN["random"]),
                             ("exchange_a", "Austausch", C.COLOR_DESIGN["exchange"])):
        ys = [100.0 * (r[key] / r["opt_a"] - 1.0) for r in rows]
        fig.add_trace(go.Bar(x=ms, y=ys, name=name, marker_color=color, text=[f"{de(v, 1)} %" for v in ys], textposition="outside"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Zahl der Messorte m (16 Kandidaten)", type="category")
    fig.update_yaxes(title="tr Γ über dem Optimum (%)", range=[0, 40])
    return _fixed(fig, 360)


def build_prior_scatter_chart(res: dict, which: str) -> go.Figure:
    """Kriterium (tr Γ) gegen den Fehler über alle Teilmengen: `phantom` (relativer Fehler für das Phantom) oder `prior` (mittlerer quadratischer Fehler bei Prior-Ziehungen)."""
    tr = np.array(res["tr"])
    err = np.array(res["err_phantom"] if which == "phantom" else res["err_prior"])
    a_opt = int(np.argmin(tr))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tr, y=err, mode="markers", name="alle Entwürfe", marker=dict(size=3, color="rgba(76, 120, 168, 0.35)"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[tr[a_opt]], y=[err[a_opt]], mode="markers", name="A-Optimum", marker=dict(size=12, color=C.COLOR_SITES, symbol="x", line=dict(width=2))))
    fig.update_xaxes(title="Kriterium tr Γ (Unsicherheit unter dem Prior)")
    fig.update_yaxes(title="relativer Fehler für das Phantom" if which == "phantom" else "mittlerer quadratischer Fehler bei Prior-Ziehungen")
    rho = res["spearman_phantom_a"] if which == "phantom" else res["spearman_prior_a"]
    fig.update_layout(title=dict(text=f"Rangkorrelation {de(rho, 2)}", font=dict(size=14)))
    return _fixed(fig, 340)
