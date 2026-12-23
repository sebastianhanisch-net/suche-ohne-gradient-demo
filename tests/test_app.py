"""AppTest: Standard, jedes Preset mit erwarteter Verdikt-Zeile, Permalink, Reglergrenzen und PDF."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import sug_constants as C
import sug_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(params=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, w in (params or {}).items():
        at.query_params[k] = w
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _verdikte(at) -> list:
    return [(kind, m.value) for kind in ("success", "info", "warning", "error") for m in getattr(at, kind)]


def test_app_laedt_mit_allen_abschnitten():
    at = _app()
    ueberschriften = [s.value for s in at.subheader]
    for titel in ("🧩 Probieren Runde für Runde", "🔬 Was kostet jeder weitere Wagen?", "🔬 Hilft gleiche Störung?", "🔬 Was, wenn der Start schlecht ist?",
                  "🔬 Was sieht ein einzelner Suchschritt?", "🚧 Wo die Annahmen enden"):
        assert titel in ueberschriften
    assert [e.label for e in at.expander if e.label.startswith("📐")] == ["📐 Mathematische Formulierung"]
    assert len(at.metric) == 4


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_die_erwartete_verdikt_zeile(name):
    from test_presets import ERWARTET
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    texte = " | ".join(f"{k}: {t}" for k, t in _verdikte(at))
    for art, teil in ERWARTET[name]:
        treffer = [t for k, t in _verdikte(at) if k == art and teil in t]
        assert treffer, (name, art, teil, texte)


def test_permalink_uebernimmt_und_rastet_ein():
    at = _app({"k": "3", "q": "1.2", "r": "99", "seed": "-5", "s": "0.1", "start": "quatsch", "tb": "3000", "n": "abc", "sk": "4"})
    assert at.sidebar.select_slider(key="wagen_wahl").value in (2, 4)            # nächste Stufe zu 3
    assert at.sidebar.select_slider(key="schwelle_wahl").value == 1.25
    assert at.sidebar.slider(key="runde_slider").value == C.RUNDEN_MAX
    assert at.sidebar.number_input(key="seed_input").value == 0
    assert at.sidebar.select_slider(key="stoer_s_wahl").value == 0.05
    assert at.sidebar.radio(key="start_wahl").value == C.DEFAULT_START
    assert at.sidebar.select_slider(key="budget_start_wahl").value == 4000
    assert at.sidebar.select_slider(key="schritt_n_wahl").value == C.DEFAULT_SCHRITT_N
    assert at.query_params["r"] == [str(C.RUNDEN_MAX)] or at.query_params["r"] == str(C.RUNDEN_MAX)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jeder_regler_an_min_und_max(state_key):
    spec = P.SETTING_SPECS[state_key]
    for wert in (spec.lo, spec.hi):
        at = _app({spec.url_param: str(wert)})
        assert not at.exception


def test_alle_regler_zugleich_am_rand():
    for seite in ("lo", "hi"):
        at = _app({spec.url_param: str(getattr(spec, seite)) for spec in P.SETTING_SPECS.values()})
        assert not at.exception


def test_pdf_erst_auf_klick():
    at = _app()
    assert not at.get("download_button")
    next(b for b in at.button if b.key == "pdf_knopf").click().run()
    assert not at.exception
    assert at.get("download_button")


def test_zufalls_seed_knopf_setzt_einen_neuen_wert():
    at = _app()
    alt = at.sidebar.number_input(key="seed_input").value
    next(b for b in at.sidebar.button if "Zufalls-Seed" in b.label).click().run()
    assert not at.exception
    neu = at.sidebar.number_input(key="seed_input").value
    assert 0 <= neu <= C.SEED_MAX and neu != alt
