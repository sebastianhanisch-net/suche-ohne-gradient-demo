"""Verdikte an von Hand gesetzten Werten: jede Schwelle, jeder Zweig und jede Zahl im Text; dazu die abgeleiteten Schwellen-Schritte an einem künstlichen Datensatz."""

import numpy as np
import pytest

import sug_constants as C
import sug_daten as D
import sug_evaluation as ev
from sug_visualization import figur_landschaft


def test_zahlenformat():
    assert ev.komma(1.0364) == "1,04" and ev.komma(1.0364, 3) == "1,036" and ev.komma(float("inf")) == "instabil" and ev.komma(None) == "instabil"
    assert ev.ganz(64) == "64" and ev.ganz(1024000) == "1\u202f024\u202f000"
    assert ev.prozent(0.033) == "3 %"


def _sk(s, g):
    return ev.verdict_skalierung(2, 1.10, {"suche": s, "reinforce": g, "kritiker": 64, "modell": 8}, 256000)


def test_verdikt_skalierung_alle_faelle():
    art, text = _sk(1000, 1000)
    assert art == "info" and "**gleich viele Schritte**" in text and "**2 Wagen** (8 Gewichte)" in text and "q90 ≤ 1,10" in text and "Zufalls-Seed 1000" in text
    art, text = _sk(16000, 4000)
    assert art == "warning" and "**braucht 4-mal so viele Schritte**" in text and "(16\u202f000 statt 4\u202f000)" in text
    art, text = _sk(4000, 16000)
    assert art == "success" and "**weniger Schritte**" in text and "4\u202f000 statt 16\u202f000 (4-mal weniger)" in text
    art, text = _sk(None, 4000)
    assert art == "warning" and "**erreicht die Schwelle nicht** bis 256\u202f000" in text and "ab 4\u202f000" in text
    art, text = _sk(4000, None)
    assert art == "success" and "Nur die **Zufallssuche**" in text and "ab 4\u202f000" in text
    art, text = _sk(None, None)
    assert art == "warning" and "**Keiner**" in text


def test_verdikt_stoerung_grenze_und_richtungen():
    assert C.GLEICH_SCHWELLE == 0.02
    art, text = ev.verdict_stoerung(1.081, 1.072, 4000)
    assert art == "info" and "Kleiner Abstand" in text and "**1,081**" in text and "**1,072**" in text and "Zufalls-Seed 1000" in text
    assert ev.verdict_stoerung(1.064, 1.014, 16000)[0] == "success"
    assert ev.verdict_stoerung(1.014, 1.064, 16000)[0] == "warning"
    assert ev.verdict_stoerung(1.10, 1.079, 16000)[0] == "success"                  # Abstand 0,021
    assert ev.verdict_stoerung(1.10, 1.081, 16000)[0] == "info"                     # Abstand 0,019
    assert ev.verdict_stoerung(float("inf"), 1.2, 1000)[0] == "success"
    assert ev.verdict_stoerung(1.2, float("inf"), 1000)[0] == "warning"


def test_verdikt_start_grenze_bei_zehn_prozent():
    assert ev.verdict_start(0.10, 0.0, 4000)[0] == "success"                        # genau 10 % gilt als stabil
    art, text = ev.verdict_start(1.0, 0.03, 4000)
    assert art == "info" and "Nur der Gradient" in text and "**100 %**" in text and "**3 %**" in text and "4\u202f000" in text
    art, text = ev.verdict_start(0.0, 0.5, 4000)
    assert art == "info" and "Nur die Zufallssuche" in text
    art, text = ev.verdict_start(1.0, 0.11, 1000)
    assert art == "warning" and "Keiner" in text


def test_verdikt_schritt_grenzen():
    assert ev.verdict_schritt(0.5, 0.9)[0] == "success"
    art, text = ev.verdict_schritt(0.49, 0.875)
    assert art == "info" and "**0,49**" in text and "**88 %**" in text and "nur grob" in text
    assert ev.verdict_schritt(0.0, 0.5)[0] == "warning" and ev.verdict_schritt(-0.2, 0.25)[0] == "warning"


def test_verdikt_runden():
    art, text = ev.verdict_runden(1.44, 1.05, 10, 320)
    assert art == "success" and "**1,050**" in text and "Start 1,440" in text and "320 Schritte" in text
    assert ev.verdict_runden(1.44, 1.051, 10, 320)[0] == "info"
    assert ev.verdict_runden(1.44, 1.44, 0, 0)[0] == "warning"
    assert ev.verdict_runden(1.44, float("inf"), 3, 96)[0] == "error"


def test_landschaft_zeigt_instabile_felder_grau():
    """Instabile Felder bekommen eine eigene graue Fläche; die Kostenfarben (hell = teuer) lassen sie leer."""
    k = np.array([0.0, 1.0])
    z = np.array([[1.0, np.inf], [2.0, 12.0]])
    fig = figur_landschaft(k, k, z, np.zeros((1, 2)), 0, (0.5, 0.5))
    kosten, instabil = fig.data[0], fig.data[1]
    assert np.isnan(kosten.z[0][1]) and instabil.z[0][1] == 1.0 and np.isnan(instabil.z[0][0]) and np.isnan(instabil.z[1][1])
    assert {stufe[1] for stufe in instabil.colorscale} == {C.FARBE_GRAU} and instabil.showscale is False


def _daten(folge):
    """Künstlicher Datensatz: q90 je Budget für die Suche auf 1 Wagen (None = instabil)."""
    return {"skalierung:1:suche": {str(b): {"mess": {"q90": q, "median": q, "instabil": 0.0}, "cfg": {}} for b, q in zip(C.BUDGETS["suche"], folge)}}


@pytest.mark.parametrize("folge, grenze, erwartet", [
    ((2.0, 1.5, 1.09, 1.05, 1.02, 1.01), 1.10, 4000),
    ((2.0, 1.09, 1.20, 1.05, 1.02, 1.01), 1.10, 16000),      # ein Rückfall: erst ab hier dauerhaft
    ((2.0, 1.5, 1.4, 1.3, 1.2, 1.11), 1.10, None),
    ((1.02, 1.02, 1.02, 1.02, 1.02, 1.02), 1.03, 256),
    ((None, None, 1.0, 1.0, 1.0, 1.0), 1.10, 4000),          # instabil zählt nie als eingehalten
    ((1.0, 1.0, 1.0, 1.0, 1.0, None), 1.10, None),
])
def test_schwelle_dauerhaft(monkeypatch, folge, grenze, erwartet):
    monkeypatch.setattr(D, "laden", lambda: _daten(folge))
    assert D.schwelle(1, "suche", grenze) == erwartet
