# Reicht Probieren? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-suche-ohne-gradient-demo.streamlit.app/)**

Demo der Reihe „Stetige Aktionen“ in den Konzepte-Demos für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. In der Reihe gibt eine Regel eine Zahl aus, zum Beispiel
die Beschleunigung eines Wagens, und nicht eine Stufe aus einer Liste. Diese Demo fragt: Reicht es, an den Gewichten der Regel zu **probieren**, ohne Gradient, Modell oder Kritiker?

Vehikel ist eine Kette aus k = 1, 2, 4 oder 8 **getrennten Wagen** (Ort und Geschwindigkeit je Wagen, Stellgröße Beschleunigung), also 2k² Gewichte (2, 8, 32, 128). Die Verfahren wissen nicht,
dass die Wagen getrennt sind (die Startregel koppelt sie allerdings nicht).

## Warum dieses Problem

Wer eine Regel durch Ausprobieren verbessert, braucht keine Ableitung und kein Modell. Die Frage ist der Preis: Wie viele Schritte in der Umgebung kostet das, verglichen mit Verfahren, die mehr wissen,
und wie wächst der Preis, wenn die Regel mehr Gewichte hat?

## Modell

- **Strecke:** x' = A x + B (u + w), je Wagen Ort und Geschwindigkeit, Störung w normalverteilt mit Stärke s = 0,2 (Grundfall), Startzustände mit Streuung 1. Kosten je Schritt xᵀx + uᵀu.
- **Regel:** u = −K x, K hat k × 2k Einträge. Startregel: 0,6 mal die beste Regel (stabil); im Experiment „Schlechter Start“ K = 0 (instabil).
- **Maß:** J(K)/J*, die mittleren Kosten der gelernten Regel ohne Würfeln durch die der besten Regel (beides exakt ausgerechnet). Instabile Läufe zählen als unendlich.
- **q90:** der Wert, den 90 % der Läufe nicht überschreiten (nächsthöherer Messwert).
- **Schritte bis zur Schwelle:** das erste geprüfte Budget, von dem an q90 bei allen größeren geprüften Budgets höchstens die Schwelle ist (1,03, 1,10 oder 1,25). Gezählt sind die Schritte in der
  Umgebung je Lauf; die Kosten während des Lernens sind nicht gezählt.

## Methodik

| Verfahren | Kurz | Wissen |
|---|---|---|
| Zufallssuche | N zufällige Änderungen der Gewichte, je zwei Probeepisoden (K + νd, K − νd), Schritt aus den b besten Richtungen, geteilt durch die Streuung ihrer Kosten (nach Mania, Guy und Recht 2018, ohne Zustandsnormierung) | nur Kosten je Episode |
| Gradient (REINFORCE) | die Regel würfelt, Aktionen mit niedrigeren Restkosten werden wahrscheinlicher; Basislinie aus demselben Stapel geschätzt (bei 1 und 2 Wagen meist mit quadratischen Merkmalen, also mit Wissen über die Form) | Zustände, Aktionen, Kosten je Schritt |
| Kritiker | schätzt die Wertmatrix aus den Daten und verbessert die Regel (LSPI, Least-Squares Policy Iteration) | wie oben, dazu die Form „quadratisch“ |
| Modell, dann rechnen | schätzt A und B mit kleinsten Quadraten und löst die Riccati-Gleichung | dazu die Form „linear“ und die Kostenmatrizen Q und R |

**Zum Namen:** „REINFORCE“ steht hier für ein Verfahren in Anlehnung an Williams (1992, Machine Learning 8, 229–256, Abschnitte 4 bis 6), nicht für dessen Verfahren unverändert: Die Demo verrechnet je Schritt die Restkosten der Episode (in der Arbeit: eine Bewertung am Episodenende, den Fall je Schritt deutet sie nur an) und schätzt die Basislinie aus demselben Stapel (dort darf die Basislinie nicht von den Ausgaben der Politik abhängen). Auch normierte, natürliche oder gekappte Schritte gehen über ihre Form hinaus (dort hängt die Schrittweite höchstens von den Gewichten und der Zeit ab). Die Sätze der Arbeit nimmt die Demo deshalb nicht in Anspruch.

**Abstimmung.** Je Budget wird die Einstellung jedes Verfahrens aus einem Gitter gewählt (16 Läufe, Zufalls-Seed 500): zuerst höchstens 20 % instabile Läufe, dann der kleinste Median, dann das
kleinste q90. Die Episodenlänge (10, 20 oder 50) wird bei allen vier Verfahren mit abgestimmt. Gemessen wird mit 32 anderen Läufen (Zufalls-Seed 1000), gegengeprüft mit Zufalls-Seed 2000. Die
Ergebnisse liegen in `sug_daten.json` (`python tools/sug_erzeugen.py`, Prüfen mit `--check`).

## Befunde und Korrekturen

**Kurz:** Auf dieser Kette findet die Suche vom stabilen Start aus eine gute Regel; bei 8 Wagen reicht es bis 256 000 Schritte für die Schwelle 1,10, nicht für 1,03. In 11 von 12 Fällen (4 Größen,
3 Schwellen, gemessen mit Zufalls-Seed 1000) liegen Zufallssuche und Gradient höchstens eine Rasterstufe (Faktor 4) auseinander; häufiger braucht der Gradient weniger Schritte (7 von 12, die Suche 3).
Kritiker und geschätztes Modell, die die Form der Aufgabe nutzen, brauchen in allen 12 Fällen weniger Schritte als beide (Kritiker mindestens 4-mal, Modell mindestens 40-mal weniger).

### Schritte bis zur Schwelle

Schritte in der Umgebung je Lauf, lineare Strecke mit k getrennten Wagen, Einstellung je Budget auf Zufalls-Seed 500 gewählt, gemessen mit 32 Läufen (Zufalls-Seed 1000). Steht eine zweite Zahl in
Klammern, ergab Zufalls-Seed 2000 diese.

**q90 ≤ 1,03**

| Wagen | Gewichte | Modell | Kritiker | Gradient | Zufallssuche |
|---|---|---|---|---|---|
| 1 | 2 | 6 (8) | 32 (24) | 16 000 (4 000) | 4 000 (16 000) |
| 2 | 8 | 12 | 128 (64) | 64 000 | 16 000 |
| 4 | 32 | 24 | 1 000 | 256 000 | 64 000 |
| 8 | 128 | 48 | 1 000 | 256 000 | nicht bis 256 000 |

**q90 ≤ 1,10**

| Wagen | Gewichte | Modell | Kritiker | Gradient | Zufallssuche |
|---|---|---|---|---|---|
| 1 | 2 | 6 | 24 | 1 000 | 4 000 |
| 2 | 8 | 12 | 64 | 4 000 | 4 000 |
| 4 | 32 | 24 | 1 000 | 16 000 | 16 000 |
| 8 | 128 | 48 | 1 000 | 64 000 | 256 000 |

**q90 ≤ 1,25**

| Wagen | Gewichte | Modell | Kritiker | Gradient | Zufallssuche |
|---|---|---|---|---|---|
| 1 | 2 | 6 (4) | 24 | 256 (1 000) | 1 000 |
| 2 | 8 | 8 | 64 | 1 000 | 4 000 |
| 4 | 32 | 16 | 1 000 | 4 000 | 16 000 |
| 8 | 128 | 32 | 1 000 | 16 000 | 64 000 |

Von 1 auf 8 Wagen (2 auf 128 Gewichte) wächst der Bedarf von Zufallssuche und Gradient bei allen drei Schwellen mindestens auf das 16-Fache, und bei keiner Verdoppelung sinkt er. Ob jede einzelne
Verdoppelung mehr Schritte kostet, hängt vom Zufalls-Seed ab. Geprüft mit den Zufalls-Seeds 1000 bis 4000 (3000 und 4000: Messung dieser README, nicht im Test).

### Median von J/J* bei großem Budget

Suche / Gradient, Zufalls-Seed 1000:

| Wagen | 16 000 Schritte | 64 000 Schritte | 256 000 Schritte |
|---|---|---|---|
| 1 | 1,002 / 1,003 | 1,002 / 1,002 | 1,001 / 1,001 |
| 2 | 1,008 / 1,017 | 1,004 / 1,005 | 1,001 / 1,003 |
| 4 | 1,045 / 1,067 | 1,015 / 1,027 | 1,009 / 1,010 |
| 8 | 1,263 / 1,153 | 1,105 / 1,053 | 1,062 / 1,023 |

Bei 8 Wagen ist der Gradient also auch im Median vorn, bei 2 und 4 Wagen die Suche.

### Hilft gleiche Störung?

1 Wagen, q90 von J/J*, Zufalls-Seed 1000:

| Störung s | Streuung Start | Schritte | Suche, eigene Störung | Suche, gleiche Störung | Gradient |
|---|---|---|---|---|---|
| 0,20 | 1 | 1 000 | 1,168 | 1,027 | 1,097 |
| 0,20 | 1 | 4 000 | 1,021 | 1,019 | 1,034 |
| 0,20 | 1 | 16 000 | 1,005 | 1,006 | 1,007 |
| 0,20 | 3 | 1 000 | 1,123 | 1,083 | 1,051 |
| 0,20 | 3 | 4 000 | 1,019 | 1,009 | 1,042 |
| 0,20 | 3 | 16 000 | 1,007 | 1,008 | 1,006 |
| 0,05 | 1 | 1 000 | 1,123 | 1,022 | 1,080 |
| 0,05 | 1 | 4 000 | 1,018 | 1,009 | 1,011 |
| 0,05 | 1 | 16 000 | 1,007 | 1,003 | 1,005 |
| 0,05 | 3 | 1 000 | 1,126 | 1,019 | 1,022 |
| 0,05 | 3 | 4 000 | 1,018 | 1,003 | 1,008 |
| 0,05 | 3 | 16 000 | 1,007 | 1,003 | 1,004 |

Bei 1 000 Schritten ist q90 mit gleicher Störung in allen vier Einstellungen und mit beiden Zufalls-Seeds um mindestens 0,039 kleiner. Bei 16 000 Schritten liegt der Abstand bei höchstens 0,005. Bei
4 000 hängt es vom Zufalls-Seed ab (Seed 1000 unter 0,02, Seed 2000 über 0,02).

### Schlechter Start (K = 0, 2 Wagen)

Zufalls-Seed 1000, 32 Läufe:

| Schritte | Suche instabil | Median | Gradient instabil | Median |
|---|---|---|---|---|
| 1 000 | 22 % | 2,138 | 16 % | 4,598 |
| 4 000 | 0 % | 1,097 | 0 % | 1,105 |
| 16 000 | 0 % | 1,044 | 0 % | 1,015 |
| 64 000 | 0 % | 1,017 | 0 % | 1,007 |

Gegengeprüft mit den Zufalls-Seeds 1000 bis 6000 (je 32 Läufe):

- Bei 1 000 Schritten sind in beiden Verfahren Läufe instabil. Welches seltener ausfällt, hängt vom Zufalls-Seed ab.
- Ab 4 000 Schritten ist kein Lauf der Suche mehr instabil, beim Gradienten je nach Seed höchstens 2 von 32 (64 000 Schritte mit den Seeds 3000 bis 6000: Messung dieser README, nicht im Test).
- Ab 16 000 Schritten ist der Gradient im Median vorn (bei 64 000 mit den Seeds 3000 bis 6000: Messung dieser README, nicht im Test).

### Ein einzelner Suchschritt

Von der Startregel aus, 32 Wiederholungen, Zufalls-Seed 1000. Kosinus zwischen Schritt und steilstem Abstieg; „bergab“ ist der Anteil mit positivem Kosinus:

| Wagen | Richtungen N | ν | Median Kosinus | bergab |
|---|---|---|---|---|
| 1 | 2 | 0,30 | 0,42 | 72 % |
| 1 | 8 | 0,30 | 0,71 | 88 % |
| 1 | 32 | 0,30 | 0,86 | 100 % |
| 4 | 2 | 0,30 | 0,09 | 72 % |
| 4 | 8 | 0,30 | 0,16 | 81 % |
| 4 | 32 | 0,30 | 0,29 | 97 % |
| 4 | 8 | 0,10 | 0,07 | 66 % |
| 4 | 8 | 1,00 | 0,17 | 78 % |

### Korrekturen gegenüber dem Plan

- **Suche gegen Gradient:** Bei 1 Wagen hängt es vom Zufalls-Seed ab, wer vorn liegt. In allen vier Seeds 1000 bis 4000 vorn ist die Suche nur bei 4 Wagen und Schwelle 1,03, bei 2 Wagen dort nur mit
  1000 und 2000. Bei 8 Wagen ist in allen vier Seeds der Gradient vorn (Seeds 3000 und 4000: Messung dieser README, nicht im Test).
- **Mehr Wagen:** „Mit jedem weiteren Wagen mehr Schritte“ trägt nur grob: Der Bedarf wächst deutlich, einzelne Verdoppelungen können aber ohne Mehraufwand bleiben.
- **Schlechter Start:** Ob die Suche robuster ist, bleibt bei 1 000 Schritten offen (hängt vom Zufalls-Seed ab). Ab 4 000 Schritten blieben instabile Läufe nur beim Gradienten, und nicht in jedem Seed.
- **Gleiche Störung:** Sie hilft bei kleinem Budget, nicht in jedem Fall.
- **Kritiker:** Bei einzelnen Budgets ist q90 unendlich, obwohl der Median bei 1,00 bis 1,02 liegt (4 Wagen 192 bis 384 und 768 Schritte, 8 Wagen 512 und 768). Die Abstimmregel wählt nach dem Median und
  lässt bis 20 % instabile Läufe zu; die Schwelle zählt erst ab dem Budget, von dem an sie dauerhaft gilt. Das fällt zu Ungunsten des Kritikers aus.
- **Rasterrand:** Der Kritiker wählt in 40 von 60 gemessenen Punkten (4 Größen, 15 Budgets) die größte geprüfte Erkundung (2,0), das Modell in 48 von 60. Auch die Suche (kleinste Schrittweite in 16,
  kürzeste Episode in 21 von 24 Punkten) und der Gradient (größtes Würfeln in 20 von 24) wählen oft den Rand des Gitters. Mehr wurde nicht gemessen; die Kosten während des Lernens sind nicht gezählt.
- **Episodenlänge:** wird bei allen vier Verfahren mit abgestimmt, nicht nur bei der Suche.

## Ehrliche Grenzen

- Alle Zahlen gelten für **lineare Strecken mit quadratischen Kosten**. Modell und Kritiker haben hier genau die passende Form; bei anderer Form ist ihr Vorsprung nicht gemessen.
- Die Wagen sind getrennt. Wer das weiß, kann jeden Wagen mit 2 Gewichten aus denselben Schritten lernen. Das ist eine Überlegung, nicht gemessen.
- Die Einstellungen sind **je Budget** ausgesucht. Wer nur eine Einstellung hat, kann schlechter liegen; das ist nicht gemessen.
- Stellgrenzen, nichtlineare Strecken und Kosten während des Lernens sind nicht gemessen.
- Gleiche Störung für zwei Probeepisoden geht nur in einer Simulation.
- Die Raster sind grob: Suche und Gradient sind in Vierer-Schritten geprüft, Faktoren zwischen ihnen sind also nur auf den Faktor 4 genau.

## Bewusst nicht enthalten

- **CEM, CMA-ES und andere Populationssuche:** Verwandt, aber eigene Demos ([cma-es-demo](https://sebastianhanisch-cma-es-demo.streamlit.app/),
  [kreuzentropie-demo](https://sebastianhanisch-kreuzentropie-demo.streamlit.app/)).
- **Zustandsnormierung der Zufallssuche** (ARS V2): hier liegen alle Zustände in derselben Größenordnung.
- **Kritiker und Modell** sind hier nur Vergleichslinien; wie sie im Einzelnen arbeiten, behandeln andere Demos der Reihe.
- **Stellgrenzen** und andere Strecken.

## Literatur

- H. Mania, A. Guy, B. Recht: *Simple random search of static linear policies is competitive for reinforcement learning.* NeurIPS 2018, arXiv 1803.07055 (in Teilen gelesen: Abschnitte 1 bis 3
  und 4.3). Dort wird berichtet, dass ARS auf einer linearen Regelaufgabe deutlich mehr Daten als LSPI braucht, um eine stabilisierende Regel zu finden (LSPI braucht dafür schon eine geeignete
  Startregel, ARS nicht), und dass das Modellverfahren um Größenordnungen sparsamer ist als beide.
- B. Recht: *A Tour of Reinforcement Learning: The View from Continuous Control.* 2019, arXiv 1806.09460 (in Teilen gelesen: Abschnitte 3.3, 4.2 und 5).

## Tests

226 Tests in `tests/`.

- **Orakel:** die Zufallssuche und ihre Probeepisoden gegen eine eigene Rechnung in reinem Python (SplitMix64 ganzzahlig, Zustände Schritt für Schritt); J(K) und die beste Regel gegen scipy und
  Fixpunktiteration; Handbeispiel für einen Suchschritt.
- **Kern:** Zufall, Formeln gegen Simulation und Differenzenquotient, Läufe unabhängig voneinander, jedes Verfahren kommt an.
- **Zahlen:** Die Tabellenzeilen dieser README werden aus `sug_daten.json` gebildet und gegen den Text geprüft; ausgewählte Messpunkte werden mit dem unveränderten Kern neu gerechnet.
- **Oberfläche:** AppTest mit jedem Preset, Permalink, Reglergrenzen, PDF erst auf Klick.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `sug_constants.py` | Messplan, Gitter, Presets, Farben |
| `sug_rng.py`, `sug_welt.py`, `sug_verfahren.py` | Zufall (SplitMix64), Strecken und Kosten, die vier Verfahren |
| `sug_ketten.py` | k getrennte Wagen |
| `sug_daten.py`, `sug_daten.json` | vorgerechnete Messungen und Auswertung |
| `sug_evaluation.py` | Verdikte und live gerechnete Experimente |
| `sug_visualization.py`, `sug_layout.py`, `sug_presets.py`, `sug_pdf_export.py`, `modul_frisch.py` | Bilder, fester Kopf, Permalink und Presets, PDF, Neuladen nach Updates |
| `tools/sug_erzeugen.py`, `tools/sug_schnell.py` | Erzeugen der Messungen (`sug_schnell` rechnet dieselben Zahlen schneller) |
| `tests/` | Tests |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12805
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
