"""k unabhängige Wagen als eine Strecke: 2k Zustände (Ort und Geschwindigkeit je Wagen), k Stellgrößen (Beschleunigung), 2k² Gewichte.

Die Regel u = -K x darf jedes Gewicht belegen; die Verfahren wissen nicht, dass die Wagen getrennt sind. k = 1 ist `sug_welt.wagen()`, k = 2 ist `sug_welt.doppelwagen()`."""

import numpy as np

import sug_welt as w


def wagen_kette(k: int, s: float = 0.2, u_max: float | None = None, s_start: float = 1.0) -> w.Strecke:
    a = np.array([[1.0, 1.0], [0.0, 1.0]])
    b = np.array([[0.0], [1.0]])
    A = np.kron(np.eye(k), a)
    B = np.kron(np.eye(k), b)
    return w.Strecke(f"wagen{k}", A, B, np.eye(2 * k), np.eye(k), s, u_max, s_start)


def anzahl_gewichte(k: int) -> int:
    return 2 * k * k


def start_regel(strecke: w.Strecke, faktor: float = 0.6) -> np.ndarray:
    """Startregel: `faktor` mal die beste Regel; 0,6 ist stabil, 0 ist instabil."""
    return faktor * w.riccati(strecke)[1]
