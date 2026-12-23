"""Feste Annahmen, Raster, Reglerstufen, Presets und Farben."""

# ---------------------------------------------------------------- Messung
SEED_ABSTIMMEN = 500
SEED_MESSEN = 1000
SEED_GEGENPROBE = 2000
LAEUFE_ABSTIMMEN = 16
LAEUFE_MESSEN = 32
SCHWELLEN = (1.03, 1.10, 1.25)
KS = (1, 2, 4, 8)                                                  # Zahl der Wagen
VERFAHREN = ("modell", "kritiker", "reinforce", "suche")
VERFAHREN_NAMEN = {"suche": "Zufallssuche (Probieren)", "reinforce": "Gradient (REINFORCE)", "kritiker": "Kritiker", "modell": "Modell, dann rechnen"}

BUDGETS_PROBIEREN = (256, 1000, 4000, 16000, 64000, 256000)       # Suche und Gradient: Raster in Vierer-Schritten
BUDGETS_KRITIKER = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1000, 2000, 4000)
BUDGETS_MODELL = (3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 1000, 4000)
BUDGETS = {"suche": BUDGETS_PROBIEREN, "reinforce": BUDGETS_PROBIEREN, "kritiker": BUDGETS_KRITIKER, "modell": BUDGETS_MODELL}

EPISODENLAENGEN = (10, 20, 50)                                     # wird für jedes Verfahren mit abgestimmt
SUCHE_ALPHA = (0.003, 0.01, 0.03, 0.1, 0.3)                        # Schrittweite
SUCHE_NU = (0.1, 0.3, 1.0)                                         # Größe der Änderung
SUCHE_NB = ((2, 2), (8, 4), (32, 16))                              # (Richtungen N, davon benutzt b)
REINFORCE_SIGMA = (0.1, 0.3, 1.0)
REINFORCE_ARTEN = (("norm", 0.01), ("norm", 0.03), ("norm", 0.1), ("natur", 0.003), ("natur", 0.01), ("natur", 0.03))
REINFORCE_E = 4
REINFORCE_DMAX = 0.1                                               # Kappung der Schrittlänge beim „natürlichen“ Schritt
KRITIKER_SIGMA = (0.3, 1.0, 2.0)
MODELL_SIGMA = (0.1, 0.3, 1.0, 2.0)


def reinforce_basen(k: int) -> tuple:
    return ("quad", "zeit") if k <= 2 else ("zeit",)


def kritiker_jede(k: int) -> tuple:
    """Abstand der Kritiker-Verbesserungen; bei vielen Gewichten sind kleine Abstände zu teuer und zu wenige Daten."""
    if k <= 2:
        return (10, 20, 50, 100, 200, 500, 1000)
    if k == 4:
        return (20, 50, 100, 200, 500, 1000)
    return (50, 100, 200, 500, 1000)


# ---------------------------------------------------------------- Experiment „Gleiche Störung“ (1 Wagen)
STOERUNG_S = (0.05, 0.2)
STOERUNG_START = (1.0, 3.0)
BUDGETS_STOERUNG = (1000, 4000, 16000, 64000)
GLEICH_SCHWELLE = 0.02                                             # q90-Abstand, unter dem es „kein Unterschied“ heißt

# ---------------------------------------------------------------- Experiment „Schlechter Start“ (2 Wagen)
K_START = 2
STARTS = ("gut", "null")                                           # gut: 0,6 mal beste Regel; null: K = 0
START_NAMEN = {"gut": "0,6 · beste Regel (stabil)", "null": "K = 0 (instabil)"}
BUDGETS_START = (1000, 4000, 16000, 64000)
BUDGETS_START_LIVE = (1000, 4000)                                  # live; 16 000 wären je Klick zu langsam und stehen vorgerechnet in der Bildunterschrift
INSTABIL_GRENZE = 0.10                                             # „stabil“: höchstens dieser Anteil instabiler Läufe

# ---------------------------------------------------------------- Experiment „Ein Suchschritt“
SCHRITT_N = (2, 8, 32)
SCHRITT_B = {2: 2, 8: 4, 32: 16}
SCHRITT_NU = (0.1, 0.3, 1.0)
SCHRITT_WAGEN = (1, 4)
SCHRITT_T = 20
SCHRITT_WIEDERHOLUNGEN = 32
KOSINUS_GUT = 0.5

# ---------------------------------------------------------------- Probieren Runde für Runde (1 Wagen)
RUNDEN_MAX = 40
BUDGET_RUNDEN = 4000                                               # Einstellung: die für 1 Wagen und dieses Budget abgestimmte

SEED_MAX = 999_999
DEFAULT_SEED = 1000

FARBE = {"suche": "#d1495b", "reinforce": "#2e86ab", "kritiker": "#3b7a57", "modell": "#7b5ea7"}
FARBE_OPT = "#222222"
FARBE_GRAU = "#9a9a9a"

# ---------------------------------------------------------------- Presets (nur Abweichungen vom Standard)
PRESETS = {
    "Standard: 2 Wagen, 8 Gewichte": {},
    "Suche vorn: 4 Wagen, Schwelle 1,03": {"wagen": 4, "schwelle": 1.03},
    "8 Wagen, 128 Gewichte": {"wagen": 8},
    "Schlechter Start K = 0": {"start": "null", "budget_start": 1000},
    "Viele Schritte: gleiche Störung": {"stoer_budget": 16000},
}
PRESET_HELP = {
    "Standard: 2 Wagen, 8 Gewichte": "Zwei Wagen, Schwelle 1,10: was brauchen die vier Verfahren?",
    "Suche vorn: 4 Wagen, Schwelle 1,03": "Strenge Schwelle: hier braucht die Zufallssuche weniger Schritte als der Gradient.",
    "8 Wagen, 128 Gewichte": "Die größte gemessene Kette.",
    "Schlechter Start K = 0": "Die Startregel stabilisiert nicht; 1 000 Schritte.",
    "Viele Schritte: gleiche Störung": "Gleiche Störung je Probepaar bei 16 000 statt 1 000 Schritten.",
}

DEFAULT_WAGEN = 2
DEFAULT_SCHWELLE = 1.10
DEFAULT_RUNDE = 10
DEFAULT_STOER_S = 0.2
DEFAULT_STOER_START = 1.0
DEFAULT_START = "gut"
DEFAULT_BUDGET_START = 4000
DEFAULT_SCHRITT_N = 8
DEFAULT_SCHRITT_NU = 0.3
DEFAULT_SCHRITT_WAGEN = 4
