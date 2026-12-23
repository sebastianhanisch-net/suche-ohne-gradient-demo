"""Jede Zahl der README: die Tabellenzeilen entstehen aus den Messungen (`readme_zeilen.py`) und müssen wörtlich in der README stehen; Sätze mit eigenen Zahlen werden einzeln geprüft."""

from pathlib import Path

import numpy as np
import pytest

import readme_zeilen as R
import sug_constants as C
import sug_daten as D
import sug_erzeugen as E
import sug_schnell
from sug_ketten import start_regel, wagen_kette

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def _zeilen():
    for name, wert in R.alle().items():
        if isinstance(wert, dict):
            for grenze, zeilen in wert.items():
                for i, z in enumerate(zeilen):
                    yield pytest.param(z, id=f"{name}-{grenze}-{i}")
        else:
            for i, z in enumerate(wert):
                yield pytest.param(z, id=f"{name}-{i}")


@pytest.mark.parametrize("zeile", list(_zeilen()))
def test_tabellenzeile_steht_in_der_readme(zeile):
    assert zeile in README, zeile


RASTER = [(k, g) for g in C.SCHWELLEN for k in C.KS]


def test_suche_und_gradient_liegen_in_11_von_12_faellen_hoechstens_eine_stufe_auseinander():
    nah = [(k, g) for k, g in RASTER if (s := D.schwelle(k, "suche", g)) and (r := D.schwelle(k, "reinforce", g)) and max(s, r) <= 4 * min(s, r)]
    assert len(RASTER) == 12 and len(nah) == 11 and "In 11 von 12 Fällen" in README
    assert set(RASTER) - set(nah) == {(8, 1.03)} and D.schwelle(8, "suche", 1.03) is None


@pytest.mark.parametrize("k, g", RASTER)
def test_kritiker_und_modell_brauchen_weniger_schritte_als_beide(k, g):
    probieren = [b for b in (D.schwelle(k, "suche", g), D.schwelle(k, "reinforce", g)) if b is not None]
    assert probieren and 4 * D.schwelle(k, "kritiker", g) <= min(probieren)
    assert 40 * D.schwelle(k, "modell", g) <= min(probieren)


def test_wachstum_mit_der_zahl_der_wagen():
    """„Nicht erreicht“ zählt als mehr als das größte geprüfte Budget. Die Seeds 3000 und 4000 der README sind nicht im Test."""
    zu_viel = 4 * C.BUDGETS_PROBIEREN[-1]
    streng = {}
    for feld in ("mess", "mess2"):
        for g in C.SCHWELLEN:
            for verfahren in ("suche", "reinforce"):
                folge = [D.schwelle(k, verfahren, g, feld) for k in C.KS]
                acht = folge[-1] or C.BUDGETS_PROBIEREN[-1]                           # nicht erreicht: mindestens dieses Budget
                assert acht >= 16 * folge[0], (feld, g, verfahren, folge)
                folge = [b or zu_viel for b in folge]
                assert all(b >= a for a, b in zip(folge, folge[1:])), (feld, g, verfahren, folge)
                streng[feld, g, verfahren] = all(b > a for a, b in zip(folge, folge[1:]))
    assert streng["mess", 1.25, "reinforce"] and not streng["mess2", 1.25, "reinforce"]        # „hängt vom Zufalls-Seed ab“


def test_kurz_saetze():
    paare = [(D.schwelle(k, "suche", g) or 10**9, D.schwelle(k, "reinforce", g)) for k, g in RASTER]
    assert (sum(r < s for s, r in paare), sum(s < r for s, r in paare)) == (7, 3) and "(7 von 12, die Suche 3)" in README
    assert D.schwelle(8, "suche", 1.10) == 256000 and D.schwelle(8, "suche", 1.03) is None
    for g in C.SCHWELLEN:                                                              # 8 Wagen: Gradient vorn, mit beiden gespeicherten Seeds
        for feld in ("mess", "mess2"):
            assert D.schwelle(8, "reinforce", g, feld) < (D.schwelle(8, "suche", g, feld) or 10**9)


def test_basislinie_und_zustandsgroessen():
    quad = [D.zeile(D.teil_skalierung(k, "reinforce"), b)["cfg"]["basis"] == "quad" for k in (1, 2) for b in D.budgets("reinforce")]
    assert len(quad) == 12 and sum(quad) >= 11                                         # „bei 1 und 2 Wagen meist mit quadratischen Merkmalen“
    st = wagen_kette(1)
    for faktor in (0.6, 1.0):                                                          # „alle Zustände in derselben Größenordnung“
        A = st.A - st.B @ start_regel(st, faktor)
        S = np.zeros((2, 2))
        for _ in range(2000):
            S = A @ S @ A.T + st.s ** 2 * st.B @ st.B.T
        assert max(np.diag(S)) < 10 * min(np.diag(S))


def test_wer_vorn_liegt_mit_beiden_seeds():
    vorn = lambda k, g, feld: (D.schwelle(k, "suche", g, feld), D.schwelle(k, "reinforce", g, feld))
    for k in (2, 4):
        for feld in ("mess", "mess2"):
            s, r = vorn(k, 1.03, feld)
            assert s < r, (k, feld)
    s1, r1 = vorn(1, 1.03, "mess")
    s2, r2 = vorn(1, 1.03, "mess2")
    assert s1 < r1 and r2 < s2                                                         # 1 Wagen: der zweite Zufalls-Seed dreht es um


def test_median_saetze():
    for k in (2, 4):
        for b in (16000, 64000, 256000):
            assert D.median(D.teil_skalierung(k, "suche"), b) <= D.median(D.teil_skalierung(k, "reinforce"), b) + 1e-12
    for b in (16000, 64000, 256000):
        assert D.median(D.teil_skalierung(8, "reinforce"), b) < D.median(D.teil_skalierung(8, "suche"), b)


def test_gleiche_stoerung_saetze():
    for s in C.STOERUNG_S:
        for start in C.STOERUNG_START:
            eigene, gleiche = D.teil_stoerung(s, start, "suche"), D.teil_stoerung(s, start, "suche_gleich")
            for feld in ("mess", "mess2"):
                assert D.q90(eigene, 1000, feld) - D.q90(gleiche, 1000, feld) >= 0.039, (s, start, feld)
                assert abs(D.q90(eigene, 16000, feld) - D.q90(gleiche, 16000, feld)) <= 0.0055, (s, start, feld)
            assert abs(D.q90(eigene, 4000) - D.q90(gleiche, 4000)) < C.GLEICH_SCHWELLE
            assert D.q90(eigene, 4000, "mess2") - D.q90(gleiche, 4000, "mess2") > C.GLEICH_SCHWELLE


def test_schlechter_start_saetze():
    for verfahren in ("suche", "reinforce"):
        for b in C.BUDGETS_START:
            anteil = D.zeile(f"start:null:{verfahren}", b)["mess"]["instabil"]
            assert (anteil > C.INSTABIL_GRENZE) if b == 1000 else anteil == 0, (verfahren, b)
    for b in (16000, 64000):
        assert D.median("start:null:reinforce", b) < D.median("start:null:suche", b)


@pytest.fixture(scope="module")
def schlechter_start_seeds():
    """K = 0 mit den Zufalls-Seeds 1000 bis 6000, mit den gespeicherten Einstellungen (`sug_schnell` ist bitgleich, `test_schnell.py`)."""
    aus = {}
    sug_schnell.aktiviere()
    try:
        for verfahren in ("suche", "reinforce"):
            st, K0, v, _, _, extra, _ = E.aufgabe(f"start:null:{verfahren}")
            for seed in range(1000, 7000, 1000):
                for b in (1000, 4000, 16000):
                    werte = E.messen(st, K0, v, D.zeile(f"start:null:{verfahren}", b)["cfg"], [b], seed, extra)[b]
                    aus[verfahren, seed, b] = E.kz(werte)
    finally:
        sug_schnell.deaktiviere()
    return aus


def test_schlechter_start_ueber_sechs_seeds(schlechter_start_seeds):
    z = schlechter_start_seeds
    seeds = range(1000, 7000, 1000)
    weniger_suche = [z["suche", s, 1000]["instabil"] < z["reinforce", s, 1000]["instabil"] for s in seeds]
    assert any(weniger_suche) and not all(weniger_suche)                                # „hängt vom Zufalls-Seed ab“
    for s in seeds:
        for verfahren in ("suche", "reinforce"):
            assert z[verfahren, s, 1000]["instabil"] > 0
        for b in (4000, 16000):
            assert z["suche", s, b]["instabil"] == 0 and z["reinforce", s, b]["instabil"] <= 2 / 32
        assert z["reinforce", s, 16000]["median"] < z["suche", s, 16000]["median"]
    assert any(z["reinforce", s, 4000]["instabil"] > 0 for s in seeds)
    for feld in ("mess", "mess2"):                                                      # 64 000: die beiden gespeicherten Seeds
        assert D.zeile("start:null:suche", 64000)[feld]["instabil"] == 0 and D.zeile("start:null:reinforce", 64000)[feld]["instabil"] <= 2 / 32
        assert D.median("start:null:reinforce", 64000, feld) < D.median("start:null:suche", 64000, feld)


def test_kritiker_und_rasterrand_saetze():
    for k, budgets in ((4, (192, 256, 384, 768)), (8, (512, 768))):
        for b in budgets:
            assert D.q90(D.teil_skalierung(k, "kritiker"), b) == float("inf")
            assert 1.0 <= D.median(D.teil_skalierung(k, "kritiker"), b) <= 1.02
    for verfahren in ("modell", "kritiker"):
        sigmas = [D.zeile(D.teil_skalierung(k, verfahren), b)["cfg"]["sigma_e"] for k in C.KS for b in D.budgets(verfahren)]
        assert len(sigmas) == 60 and f"in {sum(s == 2.0 for s in sigmas)} von 60" in README, (verfahren, sum(s == 2.0 for s in sigmas))
    cfg = {v: [D.zeile(D.teil_skalierung(k, v), b)["cfg"] for k in C.KS for b in D.budgets(v)] for v in ("suche", "reinforce")}
    alpha = sum(c["alpha"] == min(C.SUCHE_ALPHA) for c in cfg["suche"])
    kurz = sum(c["T"] == min(C.EPISODENLAENGEN) for c in cfg["suche"])
    sigma = sum(c["sigma"] == max(C.REINFORCE_SIGMA) for c in cfg["reinforce"])
    assert len(cfg["suche"]) == len(cfg["reinforce"]) == 24
    assert (alpha, kurz, sigma) == (16, 21, 20) and f"in {alpha}," in README and f"in {kurz} von 24" in README and f"in {sigma} von 24" in README


def test_jede_tabelle_der_readme_stammt_aus_den_messungen():
    """Keine Zeile mit Zahlen in den Befund-Tabellen, die nicht aus `readme_zeilen.py` kommt."""
    erlaubt = set()
    for wert in R.alle().values():
        for z in (wert.values() if isinstance(wert, dict) else [wert]):
            erlaubt.update(z)
    befunde = README.split("## Befunde und Korrekturen")[1].split("## Ehrliche Grenzen")[0]
    zahlenzeilen = [z for z in befunde.splitlines() if z.startswith("| ") and z[2].isdigit()]
    assert zahlenzeilen and set(zahlenzeilen) <= erlaubt, set(zahlenzeilen) - erlaubt
