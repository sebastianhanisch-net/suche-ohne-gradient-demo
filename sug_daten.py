"""Lesen der vorgerechneten Messungen (`sug_daten.json`, erzeugt von `tools/sug_erzeugen.py`) und die daraus abgeleiteten Größen."""

import json
from functools import lru_cache
from pathlib import Path

import sug_constants as C

DATEI = Path(__file__).resolve().parent / "sug_daten.json"


@lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def zeile(teil: str, budget: int) -> dict:
    """Ein Messpunkt: cfg, abstimm, mess (Zufalls-Seed 1000), mess2 (Zufalls-Seed 2000), bei manchen Teilen auch die 32 Einzelwerte."""
    return laden()[teil][str(budget)]


def q90(teil: str, budget: int, feld: str = "mess") -> float:
    w = zeile(teil, budget)[feld]["q90"]
    return float("inf") if w is None else w


def median(teil: str, budget: int, feld: str = "mess") -> float:
    w = zeile(teil, budget)[feld]["median"]
    return float("inf") if w is None else w


def budgets(verfahren: str) -> tuple:
    return C.BUDGETS[verfahren]


def teil_skalierung(k: int, verfahren: str) -> str:
    return f"skalierung:{k}:{verfahren}"


def teil_stoerung(s: float, start: float, art: str) -> str:
    return f"stoerung:{s}|{start}:{art}"


def schwelle(k: int, verfahren: str, grenze: float, feld: str = "mess") -> int | None:
    """Erstes geprüftes Budget (Schritte je Lauf), von dem an das q90 von J/J* bei diesem und allen größeren geprüften Budgets höchstens `grenze` ist.
    None, wenn das bis zum größten geprüften Budget nicht der Fall ist."""
    teil = teil_skalierung(k, verfahren)
    ab = None
    for b in budgets(verfahren):
        if q90(teil, b, feld) <= grenze:
            ab = b if ab is None else ab
        else:
            ab = None
    return ab


def schwellen(k: int, grenze: float, feld: str = "mess") -> dict:
    return {v: schwelle(k, v, grenze, feld) for v in C.VERFAHREN}
