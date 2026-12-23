"""Vorgerechnete Messungen der Demo: Abstimmung (Zufalls-Seed 500, 16 Läufe) und Messung (Zufalls-Seeds 1000 und 2000, je 32 Läufe) in `sug_daten.json`.

Aufruf (aus dem Demo-Ordner):
    python tools/sug_erzeugen.py                     alles Fehlende rechnen (lang, mehrere Teile; schon Gerechnetes bleibt)
    python tools/sug_erzeugen.py --teil skalierung:2:suche [weitere …]     nur diese Teile
    python tools/sug_erzeugen.py --check             die Messungen mit den gespeicherten Einstellungen neu rechnen und vergleichen
    python tools/sug_erzeugen.py --check --teil skalierung:1:modell

Abstimmung: je Einstellung 16 Läufe, mehrere Einstellungen mit denselben Würfen nebeneinander (der Kern nimmt dafür Felder statt Zahlen für
Schrittweite, Größe und Streuung). Gewählt wird je Budget: zuerst höchstens 20 % instabile Läufe, dann der kleinste Median, dann das kleinste q90.
Gemessen wird jede gewählte Einstellung allein. Dabei ist `sug_schnell` aktiv; es ändert die Zahlen nicht gegenüber dem unveränderten Kern (`tests/test_schnell.py`)."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER.parent))
sys.path.insert(0, str(HIER))

import numpy as np  # noqa: E402

import sug_constants as C  # noqa: E402
import sug_schnell  # noqa: E402
import sug_verfahren as v  # noqa: E402
import sug_welt as w  # noqa: E402
from sug_ketten import start_regel, wagen_kette  # noqa: E402

DATEI = HIER.parent / "sug_daten.json"
FUNKTION = {"suche": v.suche, "reinforce": v.reinforce, "kritiker": v.kritiker_regel, "modell": v.modell_lqr}


def gitter(verfahren: str, k: int) -> list:
    """Gruppen von Einstellungen, die sich gemeinsam rechnen lassen: [(feste Teile, [veränderliche Teile, …]), …]."""
    if verfahren == "suche":
        return [(dict(N=N, b=b, T=T), [dict(alpha=a, nu=nu) for a in C.SUCHE_ALPHA for nu in C.SUCHE_NU])
                for N, b in C.SUCHE_NB for T in C.EPISODENLAENGEN]
    if verfahren == "reinforce":
        gruppen = []
        for art in ("norm", "natur"):
            for basis in C.reinforce_basen(k):
                for T in C.EPISODENLAENGEN:
                    fest = dict(schritt=art, basis=basis, T=T, E=C.REINFORCE_E, dmax=None if art == "norm" else C.REINFORCE_DMAX)
                    var = [dict(sigma=s, alpha=a) for s in C.REINFORCE_SIGMA for r, a in C.REINFORCE_ARTEN if r == art]
                    gruppen.append((fest, var))
        return gruppen
    if verfahren == "kritiker":
        return [(dict(jede=j, t_ep=T), [dict(sigma_e=s) for s in C.KRITIKER_SIGMA]) for j in C.kritiker_jede(k) for T in C.EPISODENLAENGEN]
    return [(dict(T=T), [dict(sigma_e=s) for s in C.MODELL_SIGMA]) for T in C.EPISODENLAENGEN]


def schluessel(z):
    return (z["instabil"] > 0.2, z["median"] if z["median"] is not None else 1e300, z["q90"] if z["q90"] is not None else 1e300)


def kz(werte) -> dict:
    """Kennzahlen mit None statt unendlich (JSON)."""
    z = v.kennzahlen(werte)
    return {a: (float(b) if np.isfinite(b) else None) for a, b in z.items()}


def verhaeltnisse(st, K):
    return v.kosten_verhaeltnis(st, K)


def abstimmen(st, K0, verfahren: str, k: int, budgets: list, extra: dict | None = None, melden: str = "") -> tuple[list, list]:
    """Alle Einstellungen auf dem Abstimm-Seed. Rückgabe: (Einstellungen, [ {budget: Kennzahlen} ]); Reihenfolge = Reihenfolge des Gitters."""
    extra = extra or {}
    configs, ergebnisse = [], []
    for fest, variabel in gitter(verfahren, k):
        t0 = time.time()
        C_ = len(variabel)
        laeufe = np.tile(np.arange(C.LAEUFE_ABSTIMMEN), C_)
        kw = dict(fest)
        for name in variabel[0]:
            spalte = np.repeat(np.array([c[name] for c in variabel], dtype=np.float64), C.LAEUFE_ABSTIMMEN)
            if name == "alpha":
                spalte = spalte[:, None, None]
            elif name == "nu":
                spalte = spalte[:, None, None, None]
            kw[name] = spalte
        with np.errstate(all="ignore"):
            aus = FUNKTION[verfahren](st, K0, budgets, laeufe, C.SEED_ABSTIMMEN, **kw, **extra)
        werte = {b: verhaeltnisse(st, aus[b]) for b in budgets}
        for i, c in enumerate(variabel):
            configs.append({**fest, **c})
            ergebnisse.append({b: kz(werte[b][i * C.LAEUFE_ABSTIMMEN:(i + 1) * C.LAEUFE_ABSTIMMEN]) for b in budgets})
        print(f"   {melden} {verfahren} {fest}: {time.time() - t0:.1f} s", flush=True)
    return configs, ergebnisse


def messen(st, K0, verfahren: str, cfg: dict, budgets: list, seed: int, extra: dict | None = None) -> dict:
    with np.errstate(all="ignore"):
        aus = FUNKTION[verfahren](st, K0, budgets, np.arange(C.LAEUFE_MESSEN), seed, **cfg, **(extra or {}))
    return {b: verhaeltnisse(st, aus[b]) for b in budgets}


def abstimmen_und_messen(st, K0, verfahren: str, k: int, budgets: list, extra: dict | None = None, roh: bool = False, melden: str = "") -> dict:
    configs, erg = abstimmen(st, K0, verfahren, k, list(budgets), extra, melden)
    wahl = {b: min(range(len(configs)), key=lambda i: schluessel(erg[i][b])) for b in budgets}
    out = {str(b): dict(cfg=configs[wahl[b]], abstimm=erg[wahl[b]][b]) for b in budgets}
    je_cfg = {}
    for b in budgets:
        je_cfg.setdefault(wahl[b], []).append(b)
    for i, bs in je_cfg.items():
        for seed, feld in ((C.SEED_MESSEN, "mess"), (C.SEED_GEGENPROBE, "mess2")):
            werte = messen(st, K0, verfahren, configs[i], bs, seed, extra)
            for b in bs:
                out[str(b)][feld] = kz(werte[b])
                if roh and seed == C.SEED_MESSEN:
                    out[str(b)]["werte"] = [float(x) if np.isfinite(x) else None for x in werte[b]]
    return out


# ---------------------------------------------------------------- Teile

def teile() -> list:
    liste = []
    for k in C.KS:
        for verfahren in C.VERFAHREN:
            liste.append(f"skalierung:{k}:{verfahren}")
    for s in C.STOERUNG_S:
        for start in C.STOERUNG_START:
            for art in ("suche", "suche_gleich", "reinforce"):
                liste.append(f"stoerung:{s}|{start}:{art}")
    for verfahren in ("suche", "reinforce"):
        liste.append(f"start:null:{verfahren}")
    return liste


def aufgabe(teil: str):
    """(Strecke, K0, Verfahren, k, Budgets, extra, roh) zu einem Teil."""
    art, a, b = teil.split(":")
    if art == "skalierung":
        k = int(a)
        st = wagen_kette(k)
        return st, start_regel(st), b, k, C.BUDGETS[b], None, False
    if art == "stoerung":
        s, start = (float(x) for x in a.split("|"))
        st = wagen_kette(1, s=s, s_start=start)
        verfahren = "reinforce" if b == "reinforce" else "suche"
        extra = dict(gleiche_stoerung=True) if b == "suche_gleich" else None
        return st, start_regel(st), verfahren, 1, C.BUDGETS_STOERUNG, extra, True
    assert art == "start" and a == "null"
    st = wagen_kette(C.K_START)
    return st, start_regel(st, 0.0), b, C.K_START, C.BUDGETS_START, None, True


def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {}


def speichern(daten: dict):
    neu = DATEI.with_suffix(".tmp")        # erst daneben schreiben, dann ersetzen: ein Abbruch hinterlässt nie eine halbe Datei
    neu.write_text(json.dumps(daten, ensure_ascii=False, indent=None, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    neu.replace(DATEI)


def rechnen(namen: list, neu: bool):
    sug_schnell.aktiviere()
    for teil in namen:
        daten = laden()
        if teil in daten and not neu:
            continue
        t0 = time.time()
        st, K0, verfahren, k, budgets, extra, roh = aufgabe(teil)
        ergebnis = abstimmen_und_messen(st, K0, verfahren, k, budgets, extra, roh, melden=teil)
        daten = laden()
        daten[teil] = ergebnis
        speichern(daten)
        print(f"FERTIG {teil} ({time.time() - t0:.0f} s): " + "  ".join(f"{b}: {ergebnis[str(b)]['mess']['median']}/{ergebnis[str(b)]['mess']['q90']}" for b in budgets), flush=True)


def pruefen(namen: list) -> int:
    """Messungen mit den gespeicherten Einstellungen neu rechnen; Abweichung über 1 Promille wird gemeldet (die Abstimmung wird nicht wiederholt)."""
    sug_schnell.aktiviere()
    daten, fehler, geprueft = laden(), 0, 0
    for teil in namen:
        st, K0, verfahren, k, budgets, extra, roh = aufgabe(teil)
        je_cfg = {}
        for b in budgets:
            je_cfg.setdefault(json.dumps(daten[teil][str(b)]["cfg"], sort_keys=True), []).append(b)
        for cfg_text, bs in je_cfg.items():
            for seed, feld in ((C.SEED_MESSEN, "mess"), (C.SEED_GEGENPROBE, "mess2")):
                werte = messen(st, K0, verfahren, json.loads(cfg_text), bs, seed, extra)
                for b in bs:
                    neu, alt = kz(werte[b]), daten[teil][str(b)][feld]
                    geprueft += 1
                    for a in ("median", "q90", "instabil"):
                        if (neu[a] is None) != (alt[a] is None) or (neu[a] is not None and abs(neu[a] - alt[a]) > 1e-3 * max(1.0, abs(alt[a]))):
                            fehler += 1
                            print(f"ABWEICHUNG {teil} Budget {b} {feld} {a}: {alt[a]} -> {neu[a]}")
        print(f"geprüft {teil}", flush=True)
    print(f"GESAMT: {geprueft} Prüfungen, {fehler} Fehler")
    return fehler


def uebersicht(namen: list):
    """Gespeicherte Teile lesbar ausgeben: je Budget q90 und Median (Zufalls-Seed 1000), q90 (Zufalls-Seed 2000) und die gewählte Einstellung."""
    daten = laden()
    for teil in namen:
        if teil not in daten:
            continue
        print(f"== {teil}")
        for b in sorted(daten[teil], key=int):
            z = daten[teil][b]
            kurz = " ".join(f"{a}={x}" for a, x in z["cfg"].items() if x is not None and a not in ("E", "dmax"))
            werte = [z["mess"]["q90"], z["mess"]["median"], z["mess2"]["q90"]]
            print(f"   {int(b):>7}  " + "  ".join("   inf" if x is None else f"{x:7.3f}" for x in werte) + f"   {kurz}")


if __name__ == "__main__":
    argumente = sys.argv[1:]
    if "--uebersicht" in argumente:
        rest = [t for t in argumente if not t.startswith("--")]
        uebersicht(rest or teile())
        sys.exit(0)
    gewaehlt = argumente[argumente.index("--teil") + 1:] if "--teil" in argumente else teile()
    gewaehlt = [t for t in gewaehlt if not t.startswith("--")]
    if "--check" in argumente:
        sys.exit(1 if pruefen(gewaehlt) else 0)
    rechnen(gewaehlt, "--neu" in argumente)
    print("ALLES FERTIG", flush=True)
