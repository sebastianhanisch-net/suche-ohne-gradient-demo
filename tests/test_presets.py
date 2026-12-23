"""Presets: Vollständigkeit, gültige Werte, erwartete Verdikt-Zeile je Preset (geprüft in `test_app.py`)."""

import sug_constants as C
import sug_presets as P

# (Art, Textteil) je Preset; wird in test_app gegen die Seite geprüft
ERWARTET = {
    "Standard: 2 Wagen, 8 Gewichte": [("info", "**gleich viele Schritte**"), ("success", "Gleiche Störung **hilft**"), ("success", "**Beide kommen an**"), ("info", "**nur grob**")],
    "Suche vorn: 4 Wagen, Schwelle 1,03": [("success", "Die Zufallssuche braucht **weniger Schritte**")],
    "8 Wagen, 128 Gewichte": [("warning", "**braucht 4-mal so viele Schritte**")],
    "Schlechter Start K = 0": [("warning", "**Keiner** der beiden ist stabil")],
    "Viele Schritte: gleiche Störung": [("info", "**Kleiner Abstand**")],
}


def test_jedes_preset_hat_hilfe_und_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP) and set(ERWARTET) == set(C.PRESETS)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_sind_erlaubt():
    for name, preset in C.PRESETS.items():
        for schluessel, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[schluessel]]
            assert P.begrenze(spec, str(wert)) == wert, (name, schluessel, wert)


def test_erstes_preset_ist_der_standard():
    assert next(iter(C.PRESETS.values())) == {}


def test_setting_specs_decken_alle_preset_schluessel():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_begrenzen_weist_unsinn_ab():
    assert P.begrenze(P.SETTING_SPECS["start_wahl"], "quatsch") is None
    assert P.begrenze(P.SETTING_SPECS["seed_input"], "x") is None
    assert P.begrenze(P.SETTING_SPECS["stoer_s_wahl"], "nan") is None
    assert P.begrenze(P.SETTING_SPECS["schritt_n_wahl"], "20") in (8, 32)
