"""Die beschleunigten Fassungen des Erzeugerskripts liefern dieselben Zahlen wie der unveränderte Kern, und mehrere Einstellungen nebeneinander
rechnen dasselbe wie jede einzeln."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import sug_schnell  # noqa: E402
import sug_verfahren as v  # noqa: E402
from sug_ketten import start_regel, wagen_kette  # noqa: E402

LAEUFE = np.arange(3)
VERFAHREN = [
    (v.suche, dict(alpha=0.03, nu=0.3, N=8, b=4, T=10), [320, 960]),
    (v.suche, dict(alpha=0.03, nu=0.3, N=2, b=2, T=20, gleiche_stoerung=True), [240]),
    (v.reinforce, dict(sigma=0.3, alpha=0.03, T=10, schritt="norm", basis="zeit"), [400]),
    (v.reinforce, dict(sigma=1.0, alpha=0.01, T=20, schritt="natur", basis="quad", dmax=0.1), [400]),
    (v.kritiker_regel, dict(sigma_e=1.0, jede=40, t_ep=10), [200]),
    (v.modell_lqr, dict(sigma_e=1.0, T=20), [30]),
]


@pytest.mark.parametrize("fn, cfg, budgets", VERFAHREN, ids=[f"{f.__name__}-{i}" for i, (f, _, _) in enumerate(VERFAHREN)])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_schnell_ist_bitgleich(fn, cfg, budgets, k):
    st = wagen_kette(k)
    K0 = start_regel(st)
    normal = fn(st, K0, budgets, LAEUFE, 7, **cfg)
    sug_schnell.aktiviere()
    try:
        schnell = fn(st, K0, budgets, LAEUFE, 7, **cfg)
    finally:
        sug_schnell.deaktiviere()
    for b in budgets:
        assert np.array_equal(normal[b], schnell[b], equal_nan=True), (k, b)
    assert k > 1 or any(not np.array_equal(normal[b], np.broadcast_to(K0, normal[b].shape)) for b in budgets), "ohne Schritt prüft der Vergleich nichts"


@pytest.mark.parametrize("verfahren, fest, variabel, budgets", [
    (v.suche, dict(N=8, b=4, T=10), [dict(alpha=0.01, nu=0.1), dict(alpha=0.1, nu=1.0)], [640]),
    (v.reinforce, dict(schritt="natur", basis="quad", T=10, dmax=0.1), [dict(sigma=0.1, alpha=0.003), dict(sigma=1.0, alpha=0.03)], [400]),
    (v.kritiker_regel, dict(jede=30, t_ep=10), [dict(sigma_e=0.3), dict(sigma_e=2.0)], [90]),
    (v.modell_lqr, dict(T=10), [dict(sigma_e=0.1), dict(sigma_e=2.0)], [24]),
])
def test_nebeneinander_wie_einzeln(verfahren, fest, variabel, budgets):
    """Die Abstimmung rechnet mehrere Einstellungen in einem Aufruf; jede muss dieselben Läufe liefern wie allein."""
    st = wagen_kette(2)
    K0 = start_regel(st)
    laeufe = np.tile(LAEUFE, len(variabel))
    kw = dict(fest)
    for name in variabel[0]:
        spalte = np.repeat(np.array([c[name] for c in variabel]), len(LAEUFE))
        kw[name] = spalte[:, None, None] if name == "alpha" else spalte[:, None, None, None] if name == "nu" else spalte
    gemeinsam = verfahren(st, K0, budgets, laeufe, 500, **kw)
    for i, c in enumerate(variabel):
        allein = verfahren(st, K0, budgets, LAEUFE, 500, **fest, **c)
        for b in budgets:
            assert gemeinsam[b][i * 3:(i + 1) * 3] == pytest.approx(allein[b], rel=1e-9, abs=1e-12, nan_ok=True)
