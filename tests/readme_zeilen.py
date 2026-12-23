"""Die Tabellenzeilen der README, aus den Messungen gebildet. `test_claims.py` prüft, dass jede Zeile in der README steht; `python tests/readme_zeilen.py` gibt sie aus."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sug_constants as C  # noqa: E402
import sug_daten as D  # noqa: E402
import sug_evaluation as ev  # noqa: E402
import sug_verfahren as v  # noqa: E402

REIHENFOLGE = ("modell", "kritiker", "reinforce", "suche")


def budget(b, verfahren):
    return ev.ganz(b) if b is not None else f"nicht bis {ev.ganz(C.BUDGETS[verfahren][-1])}"


def schwellen_zeile(grenze, k):
    zellen = []
    for verfahren in REIHENFOLGE:
        a, b = D.schwelle(k, verfahren, grenze), D.schwelle(k, verfahren, grenze, "mess2")
        zellen.append(budget(a, verfahren) if a == b else f"{budget(a, verfahren)} ({budget(b, verfahren)})")
    return f"| {k} | {2 * k * k} | " + " | ".join(zellen) + " |"


def median_zeile(k):
    zellen = []
    for b in (16000, 64000, 256000):
        zellen.append(f"{ev.komma(D.median(D.teil_skalierung(k, 'suche'), b), 3)} / {ev.komma(D.median(D.teil_skalierung(k, 'reinforce'), b), 3)}")
    return f"| {k} | " + " | ".join(zellen) + " |"


def stoerung_zeile(s, start, b):
    q = [D.q90(D.teil_stoerung(s, start, art), b) for art in ("suche", "suche_gleich", "reinforce")]
    return f"| {ev.komma(s)} | {ev.komma(start, 0)} | {ev.ganz(b)} | " + " | ".join(ev.komma(x, 3) for x in q) + " |"


def start_zeile(b):
    teile = []
    for verfahren in ("suche", "reinforce"):
        z = D.zeile(f"start:null:{verfahren}", b)["mess"]
        teile.append(f"{ev.prozent(z['instabil'])} | {ev.komma(z['median'] if z['median'] is not None else float('inf'), 3)}")
    return f"| {ev.ganz(b)} | " + " | ".join(teile) + " |"


def schritt_zeile(k, N, nu, seed=C.DEFAULT_SEED):
    e = ev.schritt_experiment(k, N, nu, seed)
    return f"| {k} | {N} | {ev.komma(nu)} | {ev.komma(e['median'])} | {ev.prozent(e['bergab'])} |"


SCHRITT_FAELLE = [(1, 2, 0.3), (1, 8, 0.3), (1, 32, 0.3), (4, 2, 0.3), (4, 8, 0.3), (4, 32, 0.3), (4, 8, 0.1), (4, 8, 1.0)]


def _schlicht(zeilen: list) -> list:
    return [z.replace("\u202f", " ") for z in zeilen]      # in der README steht ein gewöhnliches Leerzeichen zwischen den Tausendern


def alle() -> dict:
    return {
        "schwellen": {g: _schlicht([schwellen_zeile(g, k) for k in C.KS]) for g in C.SCHWELLEN},
        "mediane": _schlicht([median_zeile(k) for k in C.KS]),
        "stoerung": _schlicht([stoerung_zeile(s, st, b) for s in (0.2, 0.05) for st in (1.0, 3.0) for b in (1000, 4000, 16000)]),
        "start": _schlicht([start_zeile(b) for b in C.BUDGETS_START]),
        "schritt": _schlicht([schritt_zeile(*f) for f in SCHRITT_FAELLE]),
    }


if __name__ == "__main__":
    for name, wert in alle().items():
        print(f"## {name}")
        if isinstance(wert, dict):
            for g, zeilen in wert.items():
                print(f"-- Schwelle {g}")
                print("\n".join(zeilen))
        else:
            print("\n".join(wert))
