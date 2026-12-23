"""Die vorgerechnete Datei ist vollständig und passt zum Code: ausgewählte Punkte mit den gespeicherten Einstellungen neu gerechnet (unveränderter Kern)."""

import numpy as np
import pytest

import sug_constants as C
import sug_daten as D
import sug_erzeugen as E


def test_alle_teile_und_budgets_vorhanden():
    daten = D.laden()
    assert set(daten) == set(E.teile())
    for teil in E.teile():
        budgets = E.aufgabe(teil)[4]
        assert set(daten[teil]) == {str(b) for b in budgets}, teil
        for b in budgets:
            z = daten[teil][str(b)]
            for feld in ("abstimm", "mess", "mess2"):
                assert 0.0 <= z[feld]["instabil"] <= 1.0
                assert z[feld]["median"] is None or z[feld]["median"] >= 1.0 - 1e-9, (teil, b, feld)
            assert "cfg" in z
    for teil in E.teile():
        if teil.startswith(("stoerung", "start")):
            assert all(len(D.zeile(teil, b)["werte"]) == C.LAEUFE_MESSEN for b in E.aufgabe(teil)[4])


def test_einzelwerte_passen_zu_den_kennzahlen():
    for teil in E.teile():
        if not teil.startswith(("stoerung", "start")):
            continue
        for b in E.aufgabe(teil)[4]:
            werte = np.array([np.inf if x is None else x for x in D.zeile(teil, b)["werte"]])
            neu, alt = E.kz(werte), D.zeile(teil, b)["mess"]
            for a in ("median", "q90", "instabil"):   # None steht für unendlich; approx vergleicht kein None
                assert (neu[a] is None) == (alt[a] is None), (teil, b, a, neu[a], alt[a])
                assert alt[a] is None or neu[a] == pytest.approx(alt[a], rel=1e-12), (teil, b, a)


def test_gewaehlte_einstellung_liegt_im_gitter():
    for teil in E.teile():
        _, _, verfahren, k, budgets, _, _ = E.aufgabe(teil)
        erlaubt = [{**fest, **var} for fest, variabel in E.gitter(verfahren, k) for var in variabel]
        for b in budgets:
            assert D.zeile(teil, b)["cfg"] in erlaubt, (teil, b)


PUNKTE = [
    ("skalierung:1:suche", 4000), ("skalierung:1:reinforce", 1000), ("skalierung:1:kritiker", 64), ("skalierung:1:modell", 8),
    ("skalierung:2:suche", 4000), ("skalierung:2:reinforce", 4000), ("skalierung:2:kritiker", 128), ("skalierung:2:modell", 12),
    ("skalierung:4:suche", 16000), ("skalierung:4:modell", 24), ("skalierung:8:modell", 48), ("skalierung:4:kritiker", 384),
    ("stoerung:0.2|1.0:suche_gleich", 4000), ("stoerung:0.05|3.0:suche", 4000), ("start:null:suche", 4000), ("start:null:reinforce", 4000),
]


@pytest.mark.parametrize("teil, budget", PUNKTE)
def test_messpunkt_neu_gerechnet(teil, budget):
    st, K0, verfahren, _, _, extra, _ = E.aufgabe(teil)
    eintrag = D.zeile(teil, budget)
    werte = E.messen(st, K0, verfahren, eintrag["cfg"], [budget], C.SEED_MESSEN, extra)[budget]
    neu = E.kz(werte)
    for a in ("median", "q90", "instabil"):
        if eintrag["mess"][a] is None:
            assert neu[a] is None, a
        else:
            assert neu[a] == pytest.approx(eintrag["mess"][a], rel=2e-3), a      # BLAS/LAPACK: Toleranz


def test_abstimmung_waehlt_nachvollziehbar():
    """Die Auswahl wiederholt (billigster Teil): dieselbe Einstellung je Budget oder eine mit gleichem Median."""
    teil = "skalierung:1:modell"
    st, K0, verfahren, k, budgets, extra, _ = E.aufgabe(teil)
    configs, erg = E.abstimmen(st, K0, verfahren, k, list(budgets), extra)
    for b in budgets:
        i = min(range(len(configs)), key=lambda j: E.schluessel(erg[j][b]))
        alt = D.zeile(teil, b)
        assert configs[i] == alt["cfg"] or erg[i][b]["median"] == pytest.approx(alt["abstimm"]["median"], rel=2e-3)
