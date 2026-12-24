"""Reicht Probieren? – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zufallssuche über die Gewichte einer linearen Regel (ohne Gradient) gegen drei Verfahren, die mehr wissen oder mehr rechnen: Politikgradient (REINFORCE), Kritiker und
geschätztes Modell. Die Strecke sind 1 bis 8 getrennte Wagen. Die teuren Messungen liegen vorgerechnet in `sug_daten.json` (Neuberechnung: `tools/sug_erzeugen.py`),
die Experimente mit Zufalls-Seed rechnen live.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import sug_constants as C
import sug_daten as D
import sug_evaluation as ev
import sug_welt as w
from sug_evaluation import ganz, komma, prozent
from sug_ketten import start_regel, wagen_kette
from sug_layout import dunkles_design, kopf_css
from sug_pdf_export import bericht
from sug_presets import init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params
from sug_verfahren import kennzahlen
from sug_visualization import (figur_anteil, figur_kosinus, figur_kurven, figur_landschaft, figur_paare, figur_punkte, figur_q90_stoerung, figur_wachstum)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Reicht Probieren? – Sebastian Hanisch", layout="wide")

LANDSCHAFT_K1 = np.linspace(-0.2, 1.2, 57)
LANDSCHAFT_K2 = np.linspace(0.0, 2.4, 49)


@st.cache_data(show_spinner=False)
def _landschaft():
    return ev.landschaft(LANDSCHAFT_K1, LANDSCHAFT_K2)


@st.cache_data(show_spinner=False)
def _runden(seed):
    return ev.runden_lauf(seed)


@st.cache_data(show_spinner=False)
def _start_lauf(start, verfahren, budget, seed):
    return ev.start_lauf(start, verfahren, budget, seed)


@st.cache_data(show_spinner=False)
def _schritt(k, N, nu, seed):
    return ev.schritt_experiment(k, N, nu, seed)


def _budget_text(b, verfahren):
    return ganz(b) if b is not None else f"nicht bis {ganz(D.budgets(verfahren)[-1])}"


def _k_opt_1():
    return w.riccati(wagen_kette(1))[1][0]


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in sug_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎲 Reicht Probieren?")

s1, s8 = D.schwelle(1, "suche", 1.10), D.schwelle(8, "suche", 1.10)
g1, g8 = D.schwelle(1, "reinforce", 1.10), D.schwelle(8, "reinforce", 1.10)
st.markdown(
    f"""
Eine **Regel** soll Wagen an einem Punkt halten; sie gibt für jede Beschleunigung eine **Zahl** aus, keine Stufe. Ihre **Gewichte** kann man **durch Probieren** lernen: die Gewichte
zufällig ändern, ausprobieren und ein Stück zur billigeren Seite gehen (**Zufallssuche**). Ein Gradient, ein Modell oder ein Kritiker ist dafür nicht nötig. Was kostet das gegenüber den Verfahren, die mehr wissen?

**Ergebnis in Zahlen** (Zufalls-Seed 1000): Bis 90 % der Läufe höchstens 10 % über der besten Regel liegen (q90 von J/J* ≤ 1,10), braucht die Zufallssuche bei 1 Wagen {_budget_text(s1, "suche")} Schritte
(Gradient {_budget_text(g1, "reinforce")}) und bei 8 Wagen {_budget_text(s8, "suche")} (Gradient {_budget_text(g8, "reinforce")}). In 11 von 12 gemessenen Fällen (4 Größen, 3 Schwellen) liegen beide höchstens eine Rasterstufe (Faktor 4)
auseinander. Wer vorn liegt, hängt von Schwelle und Wagenzahl ab, teils auch vom Zufalls-Seed.
Kritiker und geschätztes Modell brauchen in allen 12 Fällen weniger Schritte als beide (Kritiker mindestens 4-mal, Modell mindestens 40-mal weniger).
Voraussetzung: lineare Strecke mit k getrennten Wagen, Start bei 0,6 mal der besten Regel, je Verfahren dieselbe Art der Abstimmung.

Weiter unten: **Probieren Runde für Runde**, **Was kostet jeder weitere Wagen?**, **Hilft gleiche Störung?**, **Was, wenn der Start schlecht ist?**, **Was sieht ein Suchschritt?**, **Wo die Annahmen
enden** und die **Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Probieren mit Gewichten", expanded=True):
    st.markdown(
        r"""
1. **Stetige Aktion:** Die Stellgröße ist eine Zahl (hier: die Beschleunigung eines Wagens), nicht eine Auswahl aus wenigen Stufen.
2. **Regel und Gewichte:** Die Regel ist linear, $u = -K x$: Die Stellgrößen $u$ sind gewichtete Summen aus Ort und Geschwindigkeit $x$. Bei **k Wagen** gibt es $2k$ Zahlen im Zustand, $k$
Stellgrößen und damit $2k^2$ **Gewichte** (2, 8, 32, 128). Die Verfahren wissen nicht, dass die Wagen getrennt sind (die Startregel koppelt sie allerdings nicht).
3. **J/J*:** Die mittleren Kosten je Schritt der gelernten Regel (ohne Würfeln) durch die Kosten der besten Regel, die hier ausgerechnet werden kann. 1,00 ist perfekt, 1,10 heißt 10 % teurer.
**Instabil** heißt: Die Wagen laufen weg.
4. **Zufallssuche (Probieren):** Ändere die Gewichte in $N$ zufällige Richtungen, fahre je eine **Episode** mit $K+\nu d$ und $K-\nu d$, und gehe in die Richtung der billigeren Fahrten.
5. **Zum Vergleich:** **Gradient** (REINFORCE, die Regel würfelt und verschiebt sich zu den Aktionen mit niedrigeren Kosten), **Kritiker** (schätzt aus den Daten, wie teuer jede Aktion ist)
und **Modell, dann rechnen** (schätzt die Bewegungsgleichung und löst sie exakt). REINFORCE steht hier für ein Verfahren **in Anlehnung an** Williams (1992): Restkosten je Schritt, die Basislinie aus demselben Stapel, normierte, natürliche oder gekappte Schritte. Die Sätze der Arbeit werden nicht in Anspruch genommen.
6. **q90:** Jedes Verfahren läuft 32 Mal mit anderen Zufallszahlen. q90 ist der Wert, den 90 % der Läufe nicht überschreiten.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Wagen und Schwelle")
    wagen = st.select_slider("Zahl der Wagen k", options=C.KS, key="wagen_wahl", format_func=lambda k: f"{k} ({2 * k * k} Gewichte)",
                             help="Für das Ergebnis und die Kurven. Je Wagen ein Ort und eine Geschwindigkeit.")
    schwelle = st.select_slider("Schwelle q90 von J/J*", options=C.SCHWELLEN, key="schwelle_wahl", format_func=komma,
                                help="Wie nah 90 % der Läufe an der besten Regel liegen sollen.")
    st.header("⚙️ Runde für Runde")
    runde = st.slider("Runde", 0, C.RUNDEN_MAX, key="runde_slider", help="Eine Runde ist ein Suchschritt auf 1 Wagen. 0 ist der Start.")
    seed = st.number_input("Zufalls-Seed", 0, C.SEED_MAX, key="seed_input", step=1, help="Gilt für die live gerechneten Experimente.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)
    st.header("⚙️ Gleiche Störung (1 Wagen)")
    stoer_s = st.select_slider("Stärke der Störung s", options=C.STOERUNG_S, key="stoer_s_wahl", format_func=komma)
    stoer_start = st.select_slider("Streuung der Startzustände", options=C.STOERUNG_START, key="stoer_start_wahl", format_func=lambda x: komma(x, 0))
    stoer_budget = st.select_slider("Schritte (Verdikt, Punktbild)",options=C.BUDGETS_STOERUNG, key="stoer_budget_wahl", format_func=ganz)
    st.header("⚙️ Schlechter Start (2 Wagen)")
    start = st.radio("Startregel", options=C.STARTS, key="start_wahl", format_func=C.START_NAMEN.get)
    budget_start = st.select_slider("Schritte", options=C.BUDGETS_START_LIVE, key="budget_start_wahl", format_func=ganz)
    st.header("⚙️ Ein Suchschritt")
    schritt_n = st.select_slider("Zahl der Richtungen N", options=C.SCHRITT_N, key="schritt_n_wahl",
                                 help="Jede Richtung kostet zwei Probeepisoden. Benutzt werden die besseren b Richtungen (bei N = 2 beide, sonst die Hälfte).")
    schritt_nu = st.select_slider("Größe der Änderung ν", options=C.SCHRITT_NU, key="schritt_nu_wahl", format_func=komma)
    schritt_wagen = st.select_slider("Wagen (Suchschritt)", options=C.SCHRITT_WAGEN, key="schritt_wagen_wahl")

sync_query_params({"wagen_wahl": wagen, "schwelle_wahl": schwelle, "runde_slider": runde, "seed_input": int(seed), "stoer_s_wahl": stoer_s,
                   "stoer_start_wahl": stoer_start, "stoer_budget_wahl": stoer_budget, "start_wahl": start, "budget_start_wahl": budget_start,
                   "schritt_n_wahl": schritt_n, "schritt_nu_wahl": schritt_nu, "schritt_wagen_wahl": schritt_wagen})
wagen, schwelle, runde, seed = int(wagen), float(schwelle), int(runde), int(seed)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
sch = D.schwellen(wagen, schwelle)
spalten = st.columns(4)
for spalte, verfahren in zip(spalten, ("suche", "reinforce", "kritiker", "modell")):
    spalte.metric(C.VERFAHREN_NAMEN[verfahren], _budget_text(sch[verfahren], verfahren), delta="Schritte bis zur Schwelle", delta_color="off")
st.caption(
    f"{wagen} Wagen, {ganz(2 * wagen * wagen)} Gewichte, Schwelle q90 ≤ {komma(schwelle)}. Gezählt sind **Schritte in der Umgebung je Lauf** (die Kosten während des Lernens sind nicht "
    "gezählt). Angegeben ist das erste geprüfte Budget, von dem an die Schwelle bei allen größeren geprüften Budgets eingehalten wird; Suche und Gradient sind in Vierer-Schritten geprüft "
    f"(bis {ganz(C.BUDGETS_PROBIEREN[-1])}), Kritiker und Modell feiner (bis {ganz(C.BUDGETS_KRITIKER[-1])}). Messung mit 32 Läufen (Zufalls-Seed 1000), Einstellung je Budget auf "
    "Zufalls-Seed 500 gewählt."
)

st.markdown("## ❓ Kernfrage: Reicht Probieren?")
kind, text = ev.verdict_skalierung(wagen, schwelle, sch, C.BUDGETS_PROBIEREN[-1])
getattr(st, kind)(text)

tabelle = {v: [D.schwelle(k, v, schwelle) for k in C.KS] for v in C.VERFAHREN}
st.plotly_chart(figur_wachstum(tabelle, C.KS, C.BUDGETS_PROBIEREN[-1]), width="stretch", key="bild_wachstum")
st.caption("Jede Linie: die Schritte bis zur Schwelle, wenn die Zahl der Wagen wächst. Eine leere Raute heißt: innerhalb der geprüften Schritte nicht erreicht.")

pdf_schluessel = (wagen, schwelle)
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    zeilen = [("Wagen", f"{wagen} ({2 * wagen * wagen} Gewichte)"), ("Schwelle q90 von J/J*", komma(schwelle))]
    zeilen += [(f"Schritte bis zur Schwelle, {C.VERFAHREN_NAMEN[v]}", _budget_text(sch[v], v)) for v in C.VERFAHREN]
    st.session_state["pdf"] = (bericht("Reicht Probieren?", zeilen, [ev.verdict_skalierung(wagen, schwelle, sch, C.BUDGETS_PROBIEREN[-1])[1]]), pdf_schluessel)
if st.session_state.get("pdf", (None, None))[1] == pdf_schluessel:
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="reicht-probieren.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")

# --- Wachsendes Beispiel: Runde für Runde ------------------------------------------------------------------------------------------------------

st.subheader("🧩 Probieren Runde für Runde")
cfg = ev.runden_cfg()
lauf = _runden(seed)
je = lauf["je_runde"]
st.caption(
    f"**1 Wagen, 2 Gewichte.** Eine Runde: {cfg['N']} zufällige Richtungen, je Richtung zwei Episoden mit {cfg['T']} Schritten, also {je} Schritte. Die Einstellung ist die, die für "
    f"1 Wagen und {ganz(C.BUDGET_RUNDEN)} Schritte abgestimmt wurde. Die Höhenlinien zeigen die exakten Kosten jedes Gewichtspaars (hier möglich, weil die Strecke bekannt ist; die Suche "
    "selbst sieht nur die Kosten ihrer Proben). Dunkel ist billig, hell teuer, grau instabil."
)
K_runde = lauf["K"][runde]
proben_bild = None
if runde < C.RUNDEN_MAX:
    det = ev.runde_details(wagen_kette(1), K_runde, runde, cfg, seed)
    proben_bild = [((K_runde + cfg["nu"] * d)[0], (K_runde - cfg["nu"] * d)[0]) for d in det["d"]]
st.plotly_chart(figur_landschaft(LANDSCHAFT_K1, LANDSCHAFT_K2, _landschaft(), lauf["K"][:, 0], runde, _k_opt_1(), proben_bild), width="stretch", key="bild_landschaft")
kind, text = ev.verdict_runden(float(lauf["verhaeltnis"][0]), float(lauf["verhaeltnis"][runde]), runde, runde * je)
getattr(st, kind)(text)
if proben_bild is not None:
    st.markdown(f"**Die Proben der Runde {runde + 1}** (Kosten je Schritt jeder Probeepisode; die Suche geht in Richtung der kleineren Werte):")
    st.plotly_chart(figur_paare(det["plus"], det["minus"]), width="stretch", key="bild_proben")

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was kostet jeder weitere Wagen?")
st.caption("Regler: Zahl der Wagen, Schwelle. Linien: Median über 32 Läufe; gepunktet: q90. J/J* über 1,6 (auch instabil) ist bei 1,6 gezeichnet.")
reihen = {v: (D.budgets(v), [D.median(D.teil_skalierung(wagen, v), b) for b in D.budgets(v)], [D.q90(D.teil_skalierung(wagen, v), b) for b in D.budgets(v)])
          for v in C.VERFAHREN}
st.plotly_chart(figur_kurven(reihen, schwelle), width="stretch", key="bild_kurven")
st.markdown(f"**Schritte bis q90 ≤ {komma(schwelle)}** (k Wagen, 2k² Gewichte):")
st.table([{"Wagen": k, "Gewichte": 2 * k * k, **{C.VERFAHREN_NAMEN[v]: _budget_text(D.schwelle(k, v, schwelle), v) for v in ("suche", "reinforce", "kritiker", "modell")}}
          for k in C.KS])
s_k, g_k = D.schwelle(1, "suche", schwelle), D.schwelle(1, "reinforce", schwelle)
if s_k is not None and g_k is not None and s_k <= g_k:
    s_2, g_2 = D.schwelle(1, "suche", schwelle, "mess2"), D.schwelle(1, "reinforce", schwelle, "mess2")
    st.markdown(f"**1 Wagen:** Hier hängt es vom Zufalls-Seed ab, wer vorn liegt. Zufalls-Seed 1000: Zufallssuche ab {ganz(s_k)}, Gradient ab {ganz(g_k)} Schritten. Zufalls-Seed 2000: Zufallssuche ab "
                f"{_budget_text(s_2, 'suche')}, Gradient ab {_budget_text(g_2, 'reinforce')}.")
with st.expander("Zweiter Zufalls-Seed und gewählte Einstellungen"):
    st.markdown("Die gleichen Einstellungen, neu gemessen mit Zufalls-Seed 2000 (32 Läufe): Schritte bis zur Schwelle.")
    st.table([{"Wagen": k, **{C.VERFAHREN_NAMEN[v]: _budget_text(D.schwelle(k, v, schwelle, "mess2"), v) for v in ("suche", "reinforce", "kritiker", "modell")}} for k in C.KS])
    st.markdown(f"Einstellungen für {wagen} Wagen (je Budget die auf Zufalls-Seed 500 gewählte):")
    st.table([{"Verfahren": C.VERFAHREN_NAMEN[v], "Schritte": ganz(b),
               "Einstellung": ", ".join(f"{a} = {komma(x, 3) if isinstance(x, float) else x}" for a, x in D.zeile(D.teil_skalierung(wagen, v), b)["cfg"].items() if x is not None)}
              for v in ("suche", "reinforce") for b in C.BUDGETS_PROBIEREN])

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Hilft gleiche Störung?")
st.caption(
    "**1 Wagen.** Jede Richtung braucht zwei Probeepisoden. Haben beide **dieselbe** Störung und denselben Start, unterscheiden sich ihre Kosten nur durch die Gewichte; das geht nur in einer "
    "Simulation. Regler: Störungsstärke, Streuung der Startzustände, Schritte (für Verdikt und Punktbild)."
)
teile = {art: D.teil_stoerung(stoer_s, stoer_start, art) for art in ("suche", "suche_gleich", "reinforce")}
namen = {"suche": "Suche, eigene Störung", "suche_gleich": "Suche, gleiche Störung", "reinforce": "Gradient (REINFORCE)"}
farben = {"suche": C.FARBE["suche"], "suche_gleich": "#e09f3e", "reinforce": C.FARBE["reinforce"]}
kind, text = ev.verdict_stoerung(D.q90(teile["suche"], stoer_budget), D.q90(teile["suche_gleich"], stoer_budget), stoer_budget)
getattr(st, kind)(text)
links, rechts = st.columns(2)
punkte = {namen[a]: ([float("inf") if x is None else x for x in D.zeile(teile[a], stoer_budget)["werte"]], farben[a]) for a in teile}
links.plotly_chart(figur_punkte(punkte), width="stretch", key="bild_punkte_stoerung")
rechts.plotly_chart(figur_q90_stoerung(C.BUDGETS_STOERUNG, {namen[a]: ([D.q90(t, b) for b in C.BUDGETS_STOERUNG], farben[a]) for a, t in teile.items()}),
                    width="stretch", key="bild_q90_stoerung")
st.caption("Links die 32 Einzelläufe beim gewählten Budget, rechts q90 über die Schritte. Der Gradient hat keine Probepaare; er steht nur zum Vergleich da.")

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was, wenn der Start schlecht ist?")
st.caption(
    "**2 Wagen.** Startet die Regel bei K = 0, laufen die Wagen weg (instabil). Regler: Start, Schritte, Zufalls-Seed. Für jeden Start ist die Einstellung getrennt abgestimmt. "
    "Stabil heißt hier: höchstens 10 % der 32 Läufe instabil."
)
with st.spinner("Rechne 32 Läufe je Verfahren …"):
    q_suche = _start_lauf(start, "suche", budget_start, seed)
    q_grad = _start_lauf(start, "reinforce", budget_start, seed)
inst_s, inst_g = float(np.mean(~np.isfinite(q_suche))), float(np.mean(~np.isfinite(q_grad)))
kind, text = ev.verdict_start(inst_s, inst_g, budget_start)
getattr(st, kind)(text)
links, rechts = st.columns(2)
links.plotly_chart(figur_anteil([C.VERFAHREN_NAMEN["suche"], C.VERFAHREN_NAMEN["reinforce"]], [inst_s, inst_g], [C.FARBE["suche"], C.FARBE["reinforce"]]), width="stretch", key="bild_anteil")
rechts.plotly_chart(figur_punkte({"Zufallssuche": (q_suche, C.FARBE["suche"]), "Gradient": (q_grad, C.FARBE["reinforce"])}), width="stretch", key="bild_punkte_start")
kz_s, kz_g = kennzahlen(q_suche), kennzahlen(q_grad)
st.caption(f"J/J* im Median: Zufallssuche {komma(kz_s['median'])}, Gradient {komma(kz_g['median'])} (instabile Läufe zählen als unendlich). Rechts sind instabile und sehr teure Läufe bei 1,6 gezeichnet.")
if start == "null":
    spaeter = {v: D.median(f"start:null:{v}", 16000) for v in ("suche", "reinforce")}
    st.caption(f"Vorgerechnet für 16 000 Schritte (Zufalls-Seed 1000, Median J/J*): Zufallssuche {komma(spaeter['suche'], 3)}, Gradient {komma(spaeter['reinforce'], 3)}.")

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was sieht ein einzelner Suchschritt?")
st.caption(
    f"Ein Schritt von der Startregel aus, {C.SCHRITT_WIEDERHOLUNGEN} Mal mit anderen Zufallszahlen. Die Richtung wird mit dem **exakten** steilsten Abstieg verglichen (die Suche kennt ihn nicht). "
    f"Episoden mit {C.SCHRITT_T} Schritten. Regler: Zahl der Richtungen, Größe der Änderung, Wagen, Zufalls-Seed."
)
e4 = _schritt(schritt_wagen, schritt_n, schritt_nu, seed)
kind, text = ev.verdict_schritt(e4["median"], e4["bergab"])
getattr(st, kind)(text)
links, rechts = st.columns(2)
links.plotly_chart(figur_paare(e4["proben"]["plus"], e4["proben"]["minus"]), width="stretch", key="bild_schritt_proben")
rechts.plotly_chart(figur_kosinus(e4["kosinus"]), width="stretch", key="bild_kosinus")
st.caption(
    f"Links die Kosten der {2 * schritt_n} Probeepisoden des ersten Laufs, rechts der Kosinus aller {C.SCHRITT_WIEDERHOLUNGEN} Schritte. {2 * schritt_wagen * schritt_wagen} Gewichte, "
    f"ein Schritt kostet {ganz(2 * schritt_n * C.SCHRITT_T)} Schritte in der Umgebung."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Lineare Strecke mit quadratischen Kosten** | Kritiker und Modell haben hier die passende Form. Bei anderer Form ist ihr Vorsprung nicht gemessen. |
| **Getrennte Wagen** | Die Verfahren wissen nichts davon (die Startregel koppelt die Wagen allerdings nicht). Wer es weiß, kann jeden Wagen mit 2 Gewichten aus denselben Schritten lernen (Überlegung, nicht gemessen). |
| **Stabiler Start** | Die Ergebnisse oben starten bei 0,6 mal der besten Regel. Von K = 0 aus sind bei 2 Wagen nach 1 000 Schritten noch Läufe beider Wege instabil. Ab 4 000 Schritten ist kein Lauf der Suche mehr instabil, beim Gradienten je nach Seed noch einzelne (Zufalls-Seeds 1000 bis 6000). |
| **Gleiche Störung je Probepaar** | Geht nur in einer Simulation, nicht an einer echten Anlage. |
| **Keine Stellgrenze** | Mit Stellgrenze ist nichts gemessen. |
| **Abstimmung je Budget** | Die Einstellungen sind je Budget ausgesucht. Wer nur eine Einstellung hat, kann schlechter liegen; das ist nicht gemessen. |
"""
)

st.markdown("---")

# --- Mathematik -----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: eine lineare Strecke $x_{t+1} = A x_t + B (u_t + w_t)$ mit Störung $w_t$, und Kosten $x^\top x + u^\top u$ je Schritt. Gesucht: die Gewichte $K$ der Regel $u = -Kx$, die die
mittleren Kosten $J(K)$ klein machen. Die Verfahren sehen Zustände, Stellgrößen und Kosten (die Zufallssuche nur Kosten, das Modellverfahren kennt außerdem $Q$ und $R$). Die beste Regel $K^*$
dient zum Messen und, mit 0,6 multipliziert, als Startregel (außer beim schlechten Start $K = 0$).

| Symbol | Bedeutung |
|---|---|
| $x$ | Zustand: Ort und Geschwindigkeit je Wagen, Länge $2k$ |
| $u$ | Stellgrößen: Beschleunigung je Wagen, Länge $k$ |
| $K$ | Gewichte der Regel, $k \times 2k$ |
| $w$ | Störung, $w \sim N(0, s^2 I)$, Grundfall $s = 0{,}2$ |
| $J(K)$ | mittlere Kosten je Schritt (unendlich, wenn die Regelung instabil ist) |
| $d$ | zufällige Änderung der Gewichte, $k \times 2k$, Einträge $N(0,1)$ |
| $\nu$ | Größe der Änderung |
| $\alpha$ | Schrittweite |
| $N, b$ | Zahl der Richtungen und wie viele davon benutzt werden |
| $T$ | Schritte je Episode |

**Ein Suchschritt** (Zufallssuche nach Mania, Guy und Recht 2018, ohne Zustandsnormierung): Für $N$ Richtungen $d_i$ je eine Episode mit $K + \nu d_i$ (Kosten $c_i^+$) und $K - \nu d_i$ (Kosten
$c_i^-$). Die $b$ Richtungen mit den kleinsten $\min(c_i^+, c_i^-)$ werden behalten; $\sigma_R$ ist die Standardabweichung dieser $2b$ Kosten.

$$K \leftarrow K - \frac{\alpha}{b\,\sigma_R} \sum_{i \in \text{beste}} (c_i^+ - c_i^-)\, d_i$$

Die Teilung durch $\sigma_R$ macht den Schritt unabhängig von der Einheit der Kosten. Ein Schritt kostet $2 N T$ Schritte in der Umgebung.

**Maß:** $J(K)/J^*$ mit $J(K) = \mathrm{Spur}\big((Q + K^\top R K)\,\Sigma\big)$, $\Sigma = (A-BK)\,\Sigma\,(A-BK)^\top + s^2 B B^\top$, hier $Q = I$, $R = I$; $J^* = s^2\,\mathrm{Spur}(B^\top P B)$ mit $P$ aus der Riccati-Gleichung.

**Literatur.** H. Mania, A. Guy, B. Recht: *Simple random search of static linear policies is competitive for reinforcement learning*, NeurIPS 2018 (in Teilen gelesen: Abschnitte 1 bis 3 und 4.3).
B. Recht: *A Tour of Reinforcement Learning: The View from Continuous Control*, 2019, arXiv 1806.09460 (in Teilen gelesen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
