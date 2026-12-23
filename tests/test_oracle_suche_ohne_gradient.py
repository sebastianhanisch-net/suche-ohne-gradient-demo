"""Orakel mit anderem Rechenweg.

* Probeepisoden und Suchschritt: eigene Rechnung in reinem Python (SplitMix64 ganzzahlig, Normalwert über `statistics.NormalDist`, Zustände Schritt für Schritt, Auswahl und
  Schritt als Schleife) gegen die vektorisierte `sug_verfahren.suche`.
* J(K) und J*: scipy (diskrete Riccati- und Lyapunov-Gleichung) und Fixpunktiteration gegen `sug_welt`.
* Kette: k = 1 ist der Wagen, k = 2 der Doppelwagen des Kerns; block-diagonale Regeln kosten die Summe der Einzelwagen."""

import math
from statistics import NormalDist

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

import sug_evaluation as ev
import sug_rng as rng
import sug_verfahren as v
import sug_welt as w
from sug_ketten import start_regel, wagen_kette

MASKE = (1 << 64) - 1


def splitmix(seed, index):
    z = (seed + (index + 1) * 0x9E3779B97F4A7C15) & MASKE
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASKE
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASKE
    return z ^ (z >> 31)


def normal(seed, strom, lauf, zaehler):
    k = splitmix(seed, (strom << 48) | (lauf << 32) | zaehler) >> 12
    return NormalDist().inv_cdf((k + 0.5) / 2 ** 52)


def probekosten(k_wagen, K, seed, welt, it, T, s=0.2):
    """Mittlere Kosten je Schritt einer Episode, Schritt für Schritt in reinem Python."""
    n = 2 * k_wagen
    x = [normal(seed, 1, welt, it * n + i) for i in range(n)]
    summe = 0.0
    for t in range(T):
        u = [-sum(K[j][i] * x[i] for i in range(n)) for j in range(k_wagen)]
        summe += sum(xi * xi for xi in x) + sum(uj * uj for uj in u)
        stoer = [normal(seed, 2, welt, (it * T + t) * k_wagen + j) for j in range(k_wagen)]
        neu = []
        for j in range(k_wagen):
            ort, geschw = x[2 * j], x[2 * j + 1]
            neu += [ort + geschw, geschw + u[j] + s * stoer[j]]
        x = neu
    return summe / T


def ein_schritt(k_wagen, K, seed, lauf, it, N, b, nu, alpha, T):
    n = 2 * k_wagen
    gewichte = k_wagen * n
    d = [[[normal(seed, 6, lauf * 1000 + i, it * gewichte + j * n + e) for e in range(n)] for j in range(k_wagen)] for i in range(N)]
    plus, minus = [], []
    for i in range(N):
        Kp = [[K[j][e] + nu * d[i][j][e] for e in range(n)] for j in range(k_wagen)]
        Km = [[K[j][e] - nu * d[i][j][e] for e in range(n)] for j in range(k_wagen)]
        plus.append(probekosten(k_wagen, Kp, seed, lauf * 1000 + i, it, T))
        minus.append(probekosten(k_wagen, Km, seed, lauf * 1000 + N + i, it, T))
    beste = sorted(range(N), key=lambda i: (min(plus[i], minus[i]), i))[:b]
    werte = [c for i in beste for c in (plus[i], minus[i])]
    mittel = sum(werte) / len(werte)
    streuung = math.sqrt(sum((c - mittel) ** 2 for c in werte) / len(werte))
    return [[K[j][e] - alpha * sum((plus[i] - minus[i]) * d[i][j][e] for i in beste) / (b * streuung) for e in range(n)] for j in range(k_wagen)], plus, minus


@pytest.mark.parametrize("k_wagen, N, b, T", [(1, 2, 2, 10), (1, 8, 4, 20), (2, 8, 4, 10)])
def test_suchschritte_gegen_reine_python_rechnung(k_wagen, N, b, T):
    nu, alpha, seed = 0.3, 0.05, 1234
    st = wagen_kette(k_wagen)
    K0 = start_regel(st)
    je = 2 * N * T
    aus = v.suche(st, K0, [je, 2 * je], np.arange(2), seed, alpha=alpha, nu=nu, N=N, b=b, T=T)
    for lauf in range(2):
        K1, plus, minus = ein_schritt(k_wagen, K0.tolist(), seed, lauf, 0, N, b, nu, alpha, T)
        K2, _, _ = ein_schritt(k_wagen, K1, seed, lauf, 1, N, b, nu, alpha, T)
        assert aus[je][lauf] == pytest.approx(np.array(K1), rel=1e-6, abs=1e-8)
        assert aus[2 * je][lauf] == pytest.approx(np.array(K2), rel=1e-6, abs=1e-8)
        assert not np.allclose(K1, K0, atol=1e-4)          # es ist wirklich etwas passiert


def test_runde_details_gegen_reine_python_rechnung():
    """Die angezeigten Probekosten einer Runde sind die der eigenen Rechnung."""
    cfg = dict(N=8, b=4, T=10, nu=0.3, alpha=0.05)
    st = wagen_kette(1)
    K = start_regel(st)
    det = ev.runde_details(st, K, 3, cfg, 99)
    _, plus, minus = ein_schritt(1, K.tolist(), 99, 0, 3, cfg["N"], cfg["b"], cfg["nu"], cfg["alpha"], cfg["T"])
    assert det["plus"] == pytest.approx(plus, rel=1e-6) and det["minus"] == pytest.approx(minus, rel=1e-6)


@pytest.mark.parametrize("k_wagen", [1, 2, 4])
def test_optimum_und_kosten_gegen_scipy(k_wagen):
    st = wagen_kette(k_wagen)
    P = solve_discrete_are(st.A, st.B, st.Q, st.R)
    K_opt = np.linalg.solve(st.R + st.B.T @ P @ st.B, st.B.T @ P @ st.A)
    assert w.riccati(st)[1] == pytest.approx(K_opt, rel=1e-8, abs=1e-8)
    assert w.kosten_optimal(st) == pytest.approx(st.s ** 2 * np.trace(st.B.T @ P @ st.B), rel=1e-8)
    K = 0.7 * K_opt
    M = st.A - st.B @ K
    Sigma = solve_discrete_lyapunov(M, st.s ** 2 * st.B @ st.B.T)
    assert w.kosten(st, K) == pytest.approx(np.trace((st.Q + K.T @ st.R @ K) @ Sigma), rel=1e-8)
    S = np.zeros_like(Sigma)                                      # Fixpunktiteration Σ = M Σ M' + s² B B'
    for _ in range(3000):
        S = M @ S @ M.T + st.s ** 2 * st.B @ st.B.T
    assert w.kosten(st, K) == pytest.approx(np.trace((st.Q + K.T @ st.R @ K) @ S), rel=1e-8)


def test_getrennte_wagen_kosten_die_summe():
    einzeln = wagen_kette(1)
    K1 = start_regel(einzeln)
    K2 = 0.9 * w.riccati(einzeln)[1]
    zwei = wagen_kette(2)
    K = np.zeros((2, 4))
    K[0, :2], K[1, 2:] = K1[0], K2[0]
    assert w.kosten(zwei, K) == pytest.approx(w.kosten(einzeln, K1) + w.kosten(einzeln, K2), rel=1e-10)
    assert w.kosten_optimal(zwei) == pytest.approx(2 * w.kosten_optimal(einzeln), rel=1e-10)


def test_kette_ist_wagen_und_doppelwagen():
    for k_wagen, ref in ((1, w.wagen()), (2, w.doppelwagen())):
        st = wagen_kette(k_wagen)
        for name in ("A", "B", "Q", "R"):
            assert np.array_equal(getattr(st, name), getattr(ref, name)), (k_wagen, name)


def test_eigene_normalwerte_treffen_den_kern():
    for seed, strom, lauf, zaehler in ((1, 1, 0, 0), (1000, 6, 31007, 5000), (7, 2, 3, 123456)):
        assert float(rng.normal(seed, strom, lauf, zaehler)) == pytest.approx(normal(seed, strom, lauf, zaehler), rel=2e-9, abs=1e-12)


def test_handbeispiel_skalar_mit_exakten_kosten():
    """x' = x - kx + w, Kosten x² + u²: J(k)/s² = (1 + k²)/(k (2 - k)). Ein Suchschritt mit k = 1/2, nu = 1/4 von Hand."""
    J = lambda k: (1 + k * k) / (k * (2 - k))
    assert J(0.75) == pytest.approx((1 + 9 / 16) / (0.75 * 1.25)) and J(0.75) == pytest.approx(5 / 3) and J(0.25) == pytest.approx(17 / 7)
    mittel = (5 / 3 + 17 / 7) / 2
    streuung = math.sqrt(((5 / 3 - mittel) ** 2 + (17 / 7 - mittel) ** 2) / 2)
    assert mittel == pytest.approx(43 / 21) and streuung == pytest.approx(8 / 21)
    alpha = 1 / 20
    neu = 0.5 - alpha * (5 / 3 - 17 / 7) * 1.0 / streuung          # d = 1, ein Paar: Teiler 1 · Streuung
    assert neu == pytest.approx(0.6) and J(neu) == pytest.approx(34 / 21)
    st = w.skalar(s=0.5)
    for k in (0.25, 0.5, 0.6, 0.75):
        assert w.kosten(st, [[k]]) == pytest.approx(0.25 * J(k))
    # Kosten mal 100 ändern den Schritt nicht: Unterschied und Streuung wachsen gleich
    gross = 0.5 - alpha * (500 / 3 - 1700 / 7) / (streuung * 100)
    assert gross == pytest.approx(neu)
