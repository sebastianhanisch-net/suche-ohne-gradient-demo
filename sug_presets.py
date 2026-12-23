"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Knopf (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import sug_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object
    hi: object
    optionen: tuple | None = None      # bei Auswahlreglern: nur diese Werte sind erlaubt


def _auswahl(url_param, caster, default, optionen):
    return SettingSpec(url_param, caster, default, optionen[0], optionen[-1], tuple(optionen))


def _zu_bool(text) -> bool:
    if isinstance(text, bool):
        return text
    if str(text).lower() in ("1", "true", "ja"):
        return True
    if str(text).lower() in ("0", "false", "nein"):
        return False
    raise ValueError(text)


SETTING_SPECS = {
    "wagen_wahl": _auswahl("k", int, C.DEFAULT_WAGEN, C.KS),
    "schwelle_wahl": _auswahl("q", float, C.DEFAULT_SCHWELLE, C.SCHWELLEN),
    "runde_slider": SettingSpec("r", int, C.DEFAULT_RUNDE, 0, C.RUNDEN_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "stoer_s_wahl": _auswahl("s", float, C.DEFAULT_STOER_S, C.STOERUNG_S),
    "stoer_start_wahl": _auswahl("streu", float, C.DEFAULT_STOER_START, C.STOERUNG_START),
    "stoer_budget_wahl": _auswahl("sb", int, C.BUDGETS_STOERUNG[0], C.BUDGETS_STOERUNG),
    "start_wahl": _auswahl("start", str, C.DEFAULT_START, C.STARTS),
    "budget_start_wahl": _auswahl("tb", int, C.DEFAULT_BUDGET_START, C.BUDGETS_START_LIVE),
    "schritt_n_wahl": _auswahl("n", int, C.DEFAULT_SCHRITT_N, C.SCHRITT_N),
    "schritt_nu_wahl": _auswahl("nu", float, C.DEFAULT_SCHRITT_NU, C.SCHRITT_NU),
    "schritt_wagen_wahl": _auswahl("sk", int, C.DEFAULT_SCHRITT_WAGEN, C.SCHRITT_WAGEN),
}
PRESET_KEYS = {
    "wagen": "wagen_wahl", "schwelle": "schwelle_wahl", "runde": "runde_slider", "seed": "seed_input", "stoer_s": "stoer_s_wahl", "stoer_start": "stoer_start_wahl",
    "stoer_budget": "stoer_budget_wahl", "start": "start_wahl", "budget_start": "budget_start_wahl", "schritt_n": "schritt_n_wahl", "schritt_nu": "schritt_nu_wahl",
    "schritt_wagen": "schritt_wagen_wahl",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def begrenze(spec: SettingSpec, roh):
    """Wert aus der Adresszeile: in den Typ wandeln, Zahlen auf die nächste erlaubte Stufe bzw. die Grenzen setzen; None, wenn unbrauchbar."""
    try:
        wert = spec.caster(roh)
    except (ValueError, TypeError):
        return None
    if spec.caster is float and wert != wert:
        return None
    if spec.optionen is not None:
        if spec.caster is str:
            return wert if wert in spec.optionen else None
        return min(spec.optionen, key=lambda o: abs(o - wert))
    return min(spec.hi, max(spec.lo, wert))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglerstufen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = begrenze(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
