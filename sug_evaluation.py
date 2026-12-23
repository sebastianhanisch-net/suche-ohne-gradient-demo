"""Verdikte (reine Funktionen) und die live gerechneten Experimente."""

import numpy as np

import sug_constants as C
import sug_daten as D
import sug_rng as rng
import sug_verfahren as v
import sug_welt as w
from sug_ketten import start_regel, wagen_kette


def komma(x: float, stellen: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "instabil"
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(n: int) -> str:
    """Ganze Zahl mit schmalem Leerzeichen als Tausendertrennung."""
    return f"{int(n):,}".replace(",", "\u202f")


def prozent(anteil: float) -> str:
    return f"{round(100 * anteil):d} %"


# ------------------------------------------------------------------ Verdikte

def verdict_skalierung(k: int, grenze: float, schwellen: dict, budget_max: int) -> tuple[str, str]:
    """Vergleich Zufallssuche gegen Gradient: die Schwellen sind Schritte je Lauf oder None."""
    s, g = schwellen["suche"], schwellen["reinforce"]
    kopf = f"Mit Zufalls-Seed {C.SEED_MESSEN}, bei **{k} Wagen** ({ganz(2 * k * k)} Gewichte) und der Schwelle q90 ≤ {komma(grenze)}: "
    if s is None and g is None:
        return "warning", kopf + f"**Keiner** der beiden Wege ohne Kritiker und Modell erreicht sie bis {ganz(budget_max)} Schritte."
    if s is None:
        return "warning", kopf + f"Die Zufallssuche **erreicht die Schwelle nicht** bis {ganz(budget_max)} Schritte, der Gradient ab {ganz(g)}."
    if g is None:
        return "success", kopf + f"Nur die **Zufallssuche** erreicht sie (ab {ganz(s)} Schritten); der Gradient nicht bis {ganz(budget_max)}."
    if s == g:
        return "info", kopf + f"Die Zufallssuche braucht **gleich viele Schritte** wie der Gradient (beide ab {ganz(s)})."
    if s < g:
        return "success", kopf + f"Die Zufallssuche braucht **weniger Schritte** als der Gradient: ab {ganz(s)} statt {ganz(g)} ({komma(g / s, 0)}-mal weniger)."
    return "warning", kopf + f"Die Zufallssuche **braucht {komma(s / g, 0)}-mal so viele Schritte** wie der Gradient ({ganz(s)} statt {ganz(g)})."


def verdict_stoerung(q_getrennt: float, q_gleich: float, budget: int) -> tuple[str, str]:
    kopf = f"Bei {ganz(budget)} Schritten (Zufalls-Seed {C.SEED_MESSEN}): q90 **{komma(q_getrennt, 3)}** mit eigener Störung je Probe, **{komma(q_gleich, 3)}** mit gleicher. "
    if np.isfinite(q_getrennt) and np.isfinite(q_gleich) and abs(q_gleich - q_getrennt) < C.GLEICH_SCHWELLE:
        return "info", kopf + f"**Kleiner Abstand** (unter {komma(C.GLEICH_SCHWELLE)})."
    if q_gleich < q_getrennt:
        return "success", kopf + "Gleiche Störung **hilft**."
    return "warning", kopf + "Gleiche Störung **schadet**."


def verdict_start(instabil_suche: float, instabil_gradient: float, budget: int) -> tuple[str, str]:
    """„Stabil“ heißt: höchstens INSTABIL_GRENZE der Läufe instabil."""
    s, g = instabil_suche <= C.INSTABIL_GRENZE, instabil_gradient <= C.INSTABIL_GRENZE
    zahlen = f"Nach {ganz(budget)} Schritten sind **{prozent(instabil_suche)}** der Läufe der Zufallssuche instabil, beim Gradienten **{prozent(instabil_gradient)}**. "
    if s and g:
        return "success", zahlen + "**Beide kommen an** (höchstens 10 % instabil)."
    if g:
        return "info", zahlen + "**Nur der Gradient** ist bei diesem Budget und Zufalls-Seed stabil."
    if s:
        return "info", zahlen + "**Nur die Zufallssuche** ist bei diesem Budget und Zufalls-Seed stabil."
    return "warning", zahlen + "**Keiner** der beiden ist stabil (über 10 % instabile Läufe)."


def verdict_schritt(median_kosinus: float, anteil_bergab: float) -> tuple[str, str]:
    zahlen = (f"Über {C.SCHRITT_WIEDERHOLUNGEN} gezogene Suchschritte: Kosinus zwischen Schritt und steilstem Abstieg im Median **{komma(median_kosinus)}**, "
              f"**{prozent(anteil_bergab)}** der Schritte zeigen bergab. ")
    if median_kosinus >= C.KOSINUS_GUT:
        return "success", zahlen + "Der Schritt **zeigt bergab**."
    if median_kosinus > 0:
        return "info", zahlen + "Der Schritt zeigt **nur grob** in die richtige Richtung."
    return "warning", zahlen + "Der Schritt zeigt im Median **nicht bergab**."


def verdict_runden(verhaeltnis_start: float, verhaeltnis_jetzt: float, runde: int, schritte: int) -> tuple[str, str]:
    kopf = f"Nach {runde} Runden ({ganz(schritte)} Schritte): J/J* = **{komma(verhaeltnis_jetzt, 3)}** (Start {komma(verhaeltnis_start, 3)}). "
    if not np.isfinite(verhaeltnis_jetzt):
        return "error", kopf + "Die Regel ist **instabil** geworden."
    if verhaeltnis_jetzt <= 1.05:
        return "success", kopf + "Höchstens 5 % über der besten Regel."
    if verhaeltnis_jetzt < verhaeltnis_start:
        return "info", kopf + "Besser als am Start, noch über 5 % vom Optimum entfernt."
    return "warning", kopf + "**Nicht besser** als am Start."


# ------------------------------------------------------------------ Probieren Runde für Runde (1 Wagen)

def runden_cfg() -> dict:
    """Die für 1 Wagen und BUDGET_RUNDEN Schritte abgestimmte Einstellung der Suche."""
    return D.zeile(D.teil_skalierung(1, "suche"), C.BUDGET_RUNDEN)["cfg"]


def runde_details(strecke: w.Strecke, K: np.ndarray, it: int, cfg: dict, seed: int) -> dict:
    """Die Proben der Runde `it` (ab 0) von Lauf 0 bei den Gewichten K: Änderungen d (N, m, n) und Kosten je Schritt mit K+nu*d und K-nu*d.
    Dieselben Würfe wie im Kern (`sug_verfahren.suche`)."""
    N, T, nu = cfg["N"], cfg["T"], cfg["nu"]
    m, n = strecke.m, strecke.n
    paare_ids = v.welt_ids(np.arange(1), N).reshape(1, N)
    ids = v.welt_ids(np.arange(1), 2 * N)
    z = np.arange(m * n, dtype=np.uint64)
    d = rng.normal(seed, rng.STROM_SUCHE, paare_ids[..., None], np.uint64(it) * np.uint64(m * n) + z).reshape(1, N, m, n)
    Kpm = np.concatenate([K[None, None] + nu * d, K[None, None] - nu * d], axis=1).reshape(2 * N, m, n)
    with np.errstate(over="ignore", invalid="ignore"):
        c = w.episode(strecke, Kpm, 0.0, T, seed, ids, it)[3].mean(axis=1)
    c = np.where(np.isfinite(c) & (c < 1e30), c, 1e30)
    return dict(d=d[0], plus=c[:N], minus=c[N:])


def runden_lauf(seed: int, runden: int = C.RUNDEN_MAX) -> dict:
    """Ein Lauf der Suche auf 1 Wagen: die Gewichte nach jeder Runde (runden + 1, 2) und J/J* je Runde."""
    st = wagen_kette(1)
    K0 = start_regel(st)
    cfg = runden_cfg()
    je = 2 * cfg["N"] * cfg["T"]
    aus = v.suche(st, K0, [je * r for r in range(1, runden + 1)], np.arange(1), seed, **cfg)
    K = np.stack([K0] + [aus[je * r][0] for r in range(1, runden + 1)])
    return dict(K=K, verhaeltnis=v.kosten_verhaeltnis(st, K), je_runde=je)


def landschaft(k1: np.ndarray, k2: np.ndarray) -> np.ndarray:
    """J/J* auf einem Gitter der zwei Gewichte des einen Wagens (inf = instabil); Form (len(k2), len(k1))."""
    st = wagen_kette(1)
    jopt = w.kosten_optimal(st)
    return np.array([[w.kosten(st, [[a, b]]) / jopt for a in k1] for b in k2])


# ------------------------------------------------------------------ Schlechter Start (2 Wagen, live)

def start_cfg(start: str, verfahren: str, budget: int) -> dict:
    teil = f"start:null:{verfahren}" if start == "null" else D.teil_skalierung(C.K_START, verfahren)
    return D.zeile(teil, budget)["cfg"]


def start_lauf(start: str, verfahren: str, budget: int, seed: int) -> np.ndarray:
    """J/J* je Lauf (32 Läufe) für die abgestimmte Einstellung des Startfalls und Budgets."""
    st = wagen_kette(C.K_START)
    K0 = start_regel(st, 0.6 if start == "gut" else 0.0)
    fn = v.suche if verfahren == "suche" else v.reinforce
    with np.errstate(all="ignore"):
        K = fn(st, K0, [budget], np.arange(C.LAEUFE_MESSEN), seed, **start_cfg(start, verfahren, budget))[budget]
    return v.kosten_verhaeltnis(st, K)


# ------------------------------------------------------------------ Ein Suchschritt (live)

def kosinus(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.sum(a * b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def schritt_experiment(k: int, N: int, nu: float, seed: int) -> dict:
    """32 unabhängige Suchschritte (Läufe) von der Startregel aus. Verglichen wird die Richtung mit dem negativen exakten Gradienten.
    Für Lauf 0 zusätzlich die Kosten aller Proben."""
    st = wagen_kette(k)
    K0 = start_regel(st)
    b = C.SCHRITT_B[N]
    je = 2 * N * C.SCHRITT_T
    cfg = dict(N=N, b=b, T=C.SCHRITT_T, nu=nu, alpha=0.01)
    K1 = v.suche(st, K0, [je], np.arange(C.SCHRITT_WIEDERHOLUNGEN), seed, **cfg)[je]
    abstieg = -w.gradient(st, K0)
    cos = np.array([kosinus(k1 - K0, abstieg) for k1 in K1])
    return dict(kosinus=cos, median=float(np.median(cos)), bergab=float(np.mean(cos > 0)), proben=runde_details(st, K0, 0, cfg, seed), schritt_norm=float(np.linalg.norm(K1[0] - K0)))
