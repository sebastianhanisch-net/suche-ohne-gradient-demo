"""Plotly-Abbildungen. Alle Achsen fest (`fixedrange`), damit Touch-Scrollen nicht am Diagramm hängen bleibt."""

import numpy as np
import plotly.graph_objects as go

import sug_constants as C

DECKEL = 1.6              # J/J* darüber (auch instabil) wird in den Kurven an diesem Wert gezeichnet


def _fest(fig, hoehe=360):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22))
    return fig


def _gedeckelt(werte, deckel=DECKEL):
    return [float(min(v, deckel)) for v in werte]


def figur_kurven(reihen: dict, grenze: float):
    """J/J* über die Schritte: {Verfahren: (Budgets, Median, q90)}; Median als Linie, q90 gepunktet, Schwelle als Strich."""
    fig = go.Figure()
    xs = [x for bud, _, _ in reihen.values() for x in bud]
    for verfahren, (bud, med, q) in reihen.items():
        farbe = C.FARBE[verfahren]
        fig.add_scatter(x=list(bud), y=_gedeckelt(med), mode="lines+markers", name=C.VERFAHREN_NAMEN[verfahren], line=dict(color=farbe, width=2), legendgroup=verfahren)
        fig.add_scatter(x=list(bud), y=_gedeckelt(q), mode="lines", line=dict(color=farbe, width=1, dash="dot"), legendgroup=verfahren, showlegend=False,
                        name=f"{C.VERFAHREN_NAMEN[verfahren]}, q90")
    fig.add_scatter(x=[min(xs), max(xs)], y=[grenze, grenze], mode="lines", name="Schwelle", line=dict(color=C.FARBE_GRAU, dash="dash"))
    fig.update_xaxes(type="log", title="Schritte in der Umgebung je Lauf (logarithmisch)")
    fig.update_yaxes(title="J/J* (1 = beste Regel)", range=[0.99, DECKEL + 0.02])
    return _fest(fig, 420)


def figur_wachstum(tabelle: dict, ks: tuple, oben: int):
    """Schritte bis zur Schwelle über die Zahl der Gewichte: {Verfahren: [Schritte oder None je k]}; None als leere Raute am oberen Rand."""
    fig = go.Figure()
    x = [2 * k * k for k in ks]
    for verfahren, werte in tabelle.items():
        farbe = C.FARBE[verfahren]
        fig.add_scatter(x=[a for a, b in zip(x, werte) if b is not None], y=[b for b in werte if b is not None], mode="lines+markers", name=C.VERFAHREN_NAMEN[verfahren],
                        line=dict(color=farbe, width=2), marker=dict(size=9))
        fehlt = [a for a, b in zip(x, werte) if b is None]
        if fehlt:
            fig.add_scatter(x=fehlt, y=[oben] * len(fehlt), mode="markers", name=f"{C.VERFAHREN_NAMEN[verfahren]}: nicht erreicht",
                            marker=dict(size=12, color=farbe, symbol="diamond-open", line=dict(width=2)))
    fig.update_xaxes(type="log", title="Gewichte 2k² (1, 2, 4, 8 Wagen)", tickvals=x, ticktext=[str(a) for a in x])
    fig.update_yaxes(type="log", title="Schritte bis q90 ≤ Schwelle", range=[np.log10(2), np.log10(oben * 2)])
    return _fest(fig, 400)


def figur_landschaft(k1, k2, verhaeltnis, pfad, runde: int, k_opt, proben=None):
    """Höhenlinien von J/J* in der Gewichtsebene (instabil grau), der Weg der Suche bis `runde`, die beste Regel und die Proben der nächsten Runde."""
    fig = go.Figure()
    z = np.where(np.isfinite(verhaeltnis), np.log10(np.clip(verhaeltnis, 1.0, 1e3)), np.nan)
    stufen = [1.0, 1.02, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0]
    fig.add_heatmap(x=k1, y=k2, z=z, colorscale="Blues", reversescale=True, zmin=0, zmax=1, showscale=True,
                    colorbar=dict(title="J/J*", tickvals=[float(np.log10(s)) for s in (1.0, 1.1, 1.5, 3.0, 10.0)], ticktext=["1", "1,1", "1,5", "3", "10"], thickness=14))
    fig.add_heatmap(x=k1, y=k2, z=np.where(np.isfinite(verhaeltnis), np.nan, 1.0), colorscale=[[0.0, C.FARBE_GRAU], [1.0, C.FARBE_GRAU]], zmin=0, zmax=1,
                    showscale=False, hoverinfo="skip", name="instabil")
    fig.add_contour(x=k1, y=k2, z=z, contours=dict(coloring="none", start=float(np.log10(stufen[1])), end=float(np.log10(10.0)), size=0.1),
                    line=dict(color="rgba(0,0,0,0.25)", width=1), showscale=False, hoverinfo="skip")
    if proben is not None:
        xs, ys = [], []
        for p in proben:
            xs += [float(p[0][0]), float(p[1][0]), None]
            ys += [float(p[0][1]), float(p[1][1]), None]
        fig.add_scatter(x=xs, y=ys, mode="lines+markers", name="Probierpaare der Runde", line=dict(color="#e09f3e", width=1), marker=dict(size=7, color="#e09f3e"))
    fig.add_scatter(x=[float(a) for a in pfad[: runde + 1, 0]], y=[float(a) for a in pfad[: runde + 1, 1]], mode="lines+markers", name="Weg der Suche",
                    line=dict(color=C.FARBE["suche"], width=2), marker=dict(size=5))
    fig.add_scatter(x=[float(pfad[runde, 0])], y=[float(pfad[runde, 1])], mode="markers", name=f"nach Runde {runde}", marker=dict(size=13, color=C.FARBE["suche"]))
    fig.add_scatter(x=[float(k_opt[0])], y=[float(k_opt[1])], mode="markers", name="beste Regel", marker=dict(size=13, color=C.FARBE_OPT, symbol="star"))
    fig.update_xaxes(title="Gewicht k1 (Abweichung im Ort)", range=[float(k1[0]), float(k1[-1])])
    fig.update_yaxes(title="Gewicht k2 (Geschwindigkeit)", range=[float(k2[0]), float(k2[-1])])
    return _fest(fig, 440)


def figur_paare(plus, minus):
    """Kosten je Schritt je Richtung: mit K + nu·d und K - nu·d."""
    fig = go.Figure()
    namen = [str(i + 1) for i in range(len(plus))]
    fig.add_bar(x=namen, y=[float(min(v, 1e6)) for v in plus], name="K + ν·d", marker_color=C.FARBE["suche"])
    fig.add_bar(x=namen, y=[float(min(v, 1e6)) for v in minus], name="K − ν·d", marker_color=C.FARBE["reinforce"])
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Richtung d")
    fig.update_yaxes(title="Kosten je Schritt der Probeepisode")
    return _fest(fig, 300)


def figur_punkte(reihen: dict, deckel: float = DECKEL):
    """Die 32 Einzelwerte je Fall: {Beschriftung: (Werte, Farbe)}; instabile und größere Werte am Deckel."""
    fig = go.Figure()
    for name, (werte, farbe) in reihen.items():
        y = _gedeckelt(werte, deckel)
        fig.add_box(y=y, name=name, boxpoints="all", jitter=0.5, pointpos=0, marker=dict(color=farbe, size=5), line=dict(color=farbe))
    fig.update_yaxes(title="J/J* je Lauf", range=[0.99, deckel + 0.02])
    fig.update_layout(showlegend=False)
    return _fest(fig, 360)


def figur_q90_stoerung(budgets, reihen: dict):
    """q90 über die Schritte für die drei Fälle."""
    fig = go.Figure()
    for name, (werte, farbe) in reihen.items():
        fig.add_scatter(x=list(budgets), y=_gedeckelt(werte), mode="lines+markers", name=name, line=dict(color=farbe, width=2))
    fig.update_xaxes(type="log", title="Schritte in der Umgebung je Lauf")
    fig.update_yaxes(title="q90 von J/J*", range=[0.99, DECKEL + 0.02])
    return _fest(fig, 320)


def figur_anteil(namen: list, anteile: list, farben: list):
    fig = go.Figure()
    fig.add_bar(x=namen, y=[100 * a for a in anteile], marker_color=farben, text=[f"{round(100 * a)} %" for a in anteile], textposition="outside")
    fig.add_hline(y=100 * C.INSTABIL_GRENZE, line=dict(color=C.FARBE_GRAU, dash="dash"), annotation_text="10 %")
    fig.update_yaxes(title="Anteil instabiler Läufe (%)", range=[0, 112])
    return _fest(fig, 320)


def figur_kosinus(werte):
    fig = go.Figure()
    fig.add_histogram(x=[float(v) for v in werte], xbins=dict(start=-1.0, end=1.0, size=0.1), marker_color=C.FARBE["suche"])
    fig.add_vline(x=0, line=dict(color=C.FARBE_GRAU, dash="dash"))
    fig.update_xaxes(title="Kosinus zwischen Suchschritt und steilstem Abstieg (1 = genau bergab)", range=[-1, 1])
    fig.update_yaxes(title="Zahl der Ziehungen")
    return _fest(fig, 300)
