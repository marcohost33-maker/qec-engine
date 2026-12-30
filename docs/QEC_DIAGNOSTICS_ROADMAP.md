# QEC-Diagnostik-Harness — Roadmap (Repositioning 2026-06-18)

> Ehrliche Positionierung. Dieser Harness ist KEIN SOTA-Threshold-Tool. SOTA fuer
> Praezisions-Schwellen ist Tensor-Network/MPS-Kontraktion des statistical-mechanics
> mapping (Bravyi, Suchara & Vargo, *Phys. Rev. A* 90, 032326, 2014). Ziel hier ist
> ein **ehrliches Diagnose-/Vergleichs-Geruest**: jede Decoder-/Code-Variante wird
> gegen ein unabhaengiges Orakel und gegen eine Baseline gemessen, reproduzierbar.

## Warum dieser Harness (Gap-Analyse)

Das bestehende Repo (`a_kernel`, `mcrg*`, `ising2d`, `wolff2d`) ist ein MCMC/MCRG-
Harness fuer **kritische Exponenten** (statistische Mechanik). Es enthielt **keine**
eigentliche Fehlerkorrektur-Diagnostik: keinen Decoder, keine logische Fehlerrate,
keinen Sweep ueber die physikalische Fehlerrate. Dieser Harness fuellt genau diese
Luecke, additiv und ohne Bestehendes anzufassen.

## Inkrement 1 (DIESE PR) — Repetition-Code, exakt orakelbar  [DONE]

- Modul `src/adaptiverg_qec/qec_diagnostics.py`:
  - `logical_error_rate_exact(n, p)` — geschlossene Binomialsumme (Orakel).
  - `simulate_logical_error_rate(n, p, shots, seed)` — vektorisierte Monte-Carlo,
    Majority-Vote-Decoder, Binomial-Standardfehler + `n_sigma` gegen das Orakel.
  - `pseudo_threshold(n_small, n_large)` — exaktes `p* = 1/2` (Kurven-Schnittpunkt).
  - `run_diagnostic_sweep(...)` + `python -m adaptiverg_qec.qec_diagnostics`
    schreibt `results/qec-diagnostics-rep-code.json`.
- **Metrik (real ausgefuehrt):** logische Fehlerrate `p_L` vs. physikalische `p`
  fuer `n in {1,3,5,7}`, `p in {0.02..0.6}`, 200 000 shots/Zelle, seed=2026.
  MC trifft das exakte Binomial-Orakel ueber alle 32 Zellen (worst `n_sigma = 2.71`).
  Threshold-Verhalten sichtbar: fuer `p<1/2` faellt `p_L` mit groesserem `n`,
  fuer `p>1/2` steigt es; alle Kurven schneiden sich bei `p*=1/2`.
- Tests `tests/test_qec_diagnostics.py` (Orakel == Brute-Force, Reproduzierbarkeit,
  Silent-Failure-Gate fuer gerade/negative `n`, `p` ausserhalb [0,1], `inf/nan`,
  nicht-ganzes `n`, `shots<1`).
- **Korrektheits-Beleg (web-Falle gefangen):** die kursierende Formel
  `p_L = p^3 + 2 p^2 (1-p)` fuer `n=3` ist FALSCH (ergibt 0.019 bei p=0.1); korrekt
  `3 p^2 - 2 p^3 = 0.028`. Genau deshalb wird gegen das unabhaengig hergeleitete
  Orakel geprueft, nicht gegen eine Literatur-Formel. Test `test_n3_specific_value_p_0_1`.

## Inkrement 2 (DIESE PR) — Fit-Diagnostik gegen geschlossene Orakel  [DONE]

> **Scope-Schaerfung gegenueber der urspruenglichen Skizze (ehrlich, mit Grund).**
> Die Skizze plante zusaetzlich einen **hand-gerollten MWPM-Spacetime-Decoder** fuer
> phenomenological noise. Ein Prototyp davon wurde gebaut (scipy `linear_sum_assignment`
> als exaktes Matching) und **verworfen**: er verliess fuer `d=5` in ~2–6 % der Shots den
> Codespace (Residuum mit nicht-trivialem Syndrom) = Decoder-Bug in der Matching->
> Korrektur-Rekonstruktion. Das Codie-Verbot „KEIN Eigen-Decoder neu erfinden, wo
> etablierte Tools existieren" greift genau hier: ein korrekter Spacetime-Decoder ist
> Aufgabe von **PyMatching** (Inkr. 3, optional-Gate). Inkr. 2 liefert daher den
> vollstaendig **orakelbaren** Teil — die Fit-Diagnostik — ohne Decoder-Erfindung.

- Modul `src/adaptiverg_qec/qec_fit_diagnostics.py` (baut auf Inkr.1-Orakel auf):
  - `fit_distance_exponent(d)` — sub-threshold log-log-Steigung `p_L`-vs-`p` →
    empirischer Code-Distanz-Exponent, Orakel `(d+1)/2`.
  - `pseudo_threshold_bisection(d1,d2)` — Kurven-Kreuzungs-Bisektion → empirischer
    Pseudo-Threshold, Orakel analytisch `p* = 1/2` (Symmetrie `p_L(d,1/2)=1/2`).
  - `lambda_suppression(d,p)` — Fehler-Unterdrueckungs-Faktor `p_L(d)/p_L(d+2)`
    (Google-„below threshold"-Kennzahl), small-p-Orakel `(A_d/A_{d+2})/p`,
    `A_k = C(k,(k+1)/2)`.
  - `run_fit_diagnostics()` + `python -m adaptiverg_qec.qec_fit_diagnostics` →
    `results/qec-fit-diagnostics-rep-code.json`.
- **Metrik (real ausgefuehrt):** Exponent `d∈{3,5,7,9}` worst `abs_err=7.2e-4`;
  Pseudo-Threshold worst `abs_err=2.2e-16`; Lambda `≈3.27/3.14/3.06` (alle >1).
- **Cross-Anchor-Orakel (fuer Inkr.3 vorgesehen):** ein ML-Brute-Force-Decoder als
  unabhaengiger Gegen-Check zum Binomial-Orakel. Der eigene Prototyp wurde verworfen
  (verliess fuer `d=5` den Codespace) und kommt mit PyMatching in Inkr.3 zurueck —
  bis dahin wird **keine** Brute-Force-Vergleichszahl behauptet.
- Tests `tests/test_qec_fit_diagnostics.py` (Orakel-Vergleiche je Kennzahl +
  Silent-Failure-Gate: gerade/negative/nicht-int `d`, p_probe nicht aufsteigend/
  nicht-sub-threshold, Bisektions-Klammer ohne 0.5, Lambda-p ausserhalb (0,0.5), NaN).

## Inkrement 3 (DIESE PR) — ECHTES MWPM via Stim + PyMatching  [DONE]

- Modul `src/adaptiverg_qec/surface_decoder.py`. Decoder = **PyMatching 2** (MWPM),
  Sampling/Schaltkreis = **Stim** — KEIN Eigen-Decoder. HINTER optional-dependency-Gate
  `pip install ".[surface]"` (NICHT Kern-Dependency). Ohne das Extra importiert das Modul
  nicht und seine Tests SKIPPEN (`pytest.mark.skipif`), sie failen NICHT hart — lokal in
  einem dev-only-venv verifiziert (3 passed, 30 skipped, exit 0).
- **Absorbiert den aus Inkr.2 ausgelagerten Decoder:** der hand-gerollte Prototyp
  (Decoder-Bug, verließ den Codespace) ist durch PyMatching 2 ersetzt.
- **Orakel A (real ausgefuehrt):** Repetition-Code, code-capacity bit-flip, MWPM aus der
  Paritaets-Pruefmatrix. Auf dem 1D-Matching-Graphen IST MWPM ML-optimal -> MWPM-Monte-Carlo
  MUSS das exakte Binomial-Orakel (Inkr.1) treffen. `d∈{3,5,7}` @ p=0.10, 200 000 shots,
  zell-eigene Seeds (base 11) -> worst `n_sigma = 1.46` (rein statistische
  Uebereinstimmung). Das ist der von Inkr.2 zurueckgestellte unabhaengige
  Cross-Anchor-Decoder.
- **Orakel B (real ausgefuehrt):** Rotated-Surface-Code, code-capacity pure-X-flip
  (X_ERROR(p) nur auf Daten-Qubits, perfekte Messung, 1 Runde), MWPM via Stim-DEM +
  PyMatching. Threshold-Schaetzer = Distanz-Kurven-Kreuzung. 80 000 shots/Zelle,
  p-Fenster 0.090–0.115, ZELL-EIGENE Seeds (Audit-Fix: vorher teilten alle Zellen einer
  Kurve denselben Sampler-Seed -> rangkorrelierte Punkte, und die fruehere Bestmarke
  `(9,11): abs_err=0.0015` war ein Artefakt dieser Korrelation):
  `(7,9)->0.0980`, `(9,11)->0.0962`, `(7,11)->0.0970`; **best pair (7,9): `p_th = 0.0980`
  vs publiziert 0.103 -> `abs_err = 0.0050`** (ehrlicher, weil unabhaengige Zellen).
- **Korrektheits-Disziplin (ehrlich, kein Overclaim):** validiert gegen den MWPM-Wert
  **0.103** (Dennis, Kitaev, Landahl & Preskill, J. Math. Phys. 43, 4452 (2002) =
  Nulltemperatur-RBIM), BEWUSST NICHT gegen den optimalen ML/Tensor-Network-Threshold
  **0.1094** (Nishimori-Punkt 2D-RBIM). MWPM ist near-optimal aber sub-optimal; ein
  Schaetzer, der 0.109 „erreicht", waere verdaechtig. Endliche Distanzen -> keine L->oo-FSS;
  der Kreuzungs-Schaetzer liegt systematisch unterhalb; der Distanz-Drift ist bei
  80k Shots/Zelle mit unabhaengigen Seeds nicht aufgeloest.
- `results/qec-surface-mwpm.json` (`python -m adaptiverg_qec.surface_decoder`). Tests
  `tests/test_surface_decoder.py` (Orakel A/B + Threshold-Verhalten + Silent-Failure-Gate
  + optional-dep-Gate-Verhalten).
- **Inkrement 3.1 [CODE+TESTS 2026-09-19; Gate-Log 2026-10-07 `results/qec-multiround-evidence.json`, Q1–Q3]:
  Multi-Round-Phenomenological-Baseline.** Erst mit committetem, regenerierbarem Gate-Log
  gilt das Inkrement als erledigt (AGENTS.md Working agreement 1).
  `surface_phenomenological_logical_error_rate` nutzt Stim `rotated_memory_x/z` mit exakt
  dokumentierter Noise-Policy: `before_round_data_depolarization=p_data` plus
  `before_measure_flip_probability=p_meas`, ansonsten ideale Operationen. Der Stim-DEM
  wird graphlike zerlegt und direkt mit PyMatching-MWPM dekodiert; `rounds` ist frei waehlbar.
  Zero-noise-Orakel, Seed-Reproduzierbarkeit, X/Z-Memory und Negativgrenzen sind getestet.
  **Claim ceiling:** bewusst NOCH KEIN 2.9%-Threshold-Claim, weil Stim-Daten-Depolarisierung
  nicht ohne Kalibrierung mit jeder historischen Phenomenological-Konvention identisch ist.
  **Naechster Schritt:** research-grade p×d×rounds-Sweeps mit Sinter, Wilson/Beta-Binomial-
  Intervallen, FSS-Kreuzungsmodell und apples-to-apples Literaturmodell; danach circuit-level
  noise + correlated matching als separate Decoder-Linse.

## Inkrement 3.2 — NoiseProfile + ExperimentManifest v2  [CODE+TESTS 2026-09-19; Gate-Log 2026-10-07, Q4/Q10]

Erst mit einem committeten Gate-Log in `results/`, das den Manifest-Ausfuehrungspfad
(`run_experiment_manifest`) tatsaechlich faehrt, gilt das Inkrement als erledigt
(AGENTS.md Working agreement 1); `results/qec-surface-mwpm.json` ist aelter und faehrt
diesen Pfad nicht.

- `StimNoiseProfile` serialisiert die vier von Stim `Circuit.generated` verwendeten
  Noise-Achsen (data depolarization, measurement flip, Clifford depolarization, reset flip)
  mit Schema-Version, strikter Validierung und SHA-256-Fingerprint.
- `QECExperimentManifestV2` bindet Code-Familie, X/Z-Memory, Distanzen, Runden-Policy,
  Shot-Budget, Decoder, NoiseProfile und Seed-Policy in einen reproduzierbaren Vertrag.
- Zell-Seeds werden aus dem Run-Vertrag per SHA-256 abgeleitet (ohne `environment`,
  das reine Provenienz ist -- derselbe Vertrag zieht auf anderer Hardware denselben Strom); eine
  Aenderung des Noise-Kanals ist damit sichtbar auch eine neue RNG-Zellidentitaet.
- `run_experiment_manifest` fuehrt diesen Vertrag direkt ueber Stim DEM -> PyMatching aus
  und schreibt Manifest-Fingerprint sowie Dependency-Versionen in das Ergebnis.
- **Claim ceiling bleibt bounded simulation.** FSS, Sinter, sequential stopping und
  Literatur-Promotion sind der naechste Schritt.

## Inkrement 3.3 — Gate-Log 3.1/3.2 + gepaarter Decoder-A/B  [DONE 2026-10-07]

`qec_evidence.py` faehrt die echten Pfade (`run_experiment_manifest`, Stim DEM -> PyMatching) und
schreibt `results/qec-multiround-evidence.json`; Exit != 0 bei jedem FAIL, ohne Extras Exit 2
(NOT_RUN). Der CI-Job `surface` fuehrt es aus und laedt das Log hoch (`if-no-files-found: error`).

`qec_decoder_ab.py`: Baseline `pymatching-mwpm-dem` und Kandidat `pymatching-correlated-mwpm-dem`
dekodieren DIESELBEN Shots je Manifest-Zelle (ein Sampler-Aufruf, Zell-Seed aus dem Manifest);
die Baseline nutzt denselben Seed und Pfad wie `run_experiment_manifest` (gleiche Fehlerzahl, Gate Q10);
jede Zelle traegt den SHA-256 beider Fehlvektoren, eine Wiederholung ist damit shot-genau pruefbar. Statistik: exakter
bedingter McNemar (Gate), mid-p (Diagnose), gepaarter Multinomial-Bootstrap fuer Delta,
Clopper-Pearson je Arm, ungepaartes Wald-CI nur als Vergleich.

| Gate | Pruefung | Gemessen (Default-Budget) |
|---|---|---|
| Q1 | p=0 -> 0 Fehler, d=3,5,7, X/Z | 0/2000 je Zelle |
| Q2 | phenom p=0.01: p_L faellt streng, 99%-CP disjunkt | 531 / 158 / 39 von 60k (d=3/5/7) |
| Q3 | phenom p=0.06: p_L steigt (Gegenrichtung) | 3925 / 4806 / 5921 von 20k |
| Q4 | Manifest-JSON-Replay bitgleich; base_seed+1 -> andere Ergebnisse (nur p_L-Felder gehasht) | Hash gleich / verschieden |
| Q5 | McNemar == `scipy.stats.binomtest` | max diff = 0 (157 Tafeln, Gate-Schwelle 1e-12) |
| Q6 | DEM ohne Hyperkanten -> Correlated bitgleich | b=c=0 bei 276 bzw. 104 Fehlern |
| Q7 | Baseline vs Baseline | b=c=0, p=1, Delta=0 |
| Q8 | circuit-level p=0.006, d=5: Correlated besser | 881 -> 709 von 40k, b=368, c=196, p~4e-13, CI(Delta)=[-0.0055, -0.0031] |
| Q9 | gepaart/ungepaart-CI-Breite < 0.8; Gegenkontrolle gleiche Raender + unabhaengige Paarung in [0.9, 1.1] | 0.44 / 0.60 vs 0.99 / 1.00 (d=3/5) |
| Q10 | A/B-Baseline: gleicher Seed + Fehlerzahl wie Manifest-Lauf; Wiederholung shot-genau (SHA-256) | ja |

**Claim ceiling:** bounded simulation (T1-Kandidat). Die Correlated-Matching-Verbesserung gilt
fuer den deklarierten Stim-Circuit-Noise-Vertrag (SD-artige Gleichgewichtung aller vier Achsen)
und ist nur bei d=5 signifikant (Gate Q8); bei d=3 ist der Unterschied NICHT signifikant
(b=188, c=170, McNemar p~0.37, CI(Delta) enthaelt 0); kein Threshold, keine FSS, keine Latenz (Python-Wallclock ist kein Benchmark),
keine Uebertragung auf Hardware oder andere Noise-Konventionen.
**Naechster Schritt:** Sweep-Engine mit fester vorregistrierter p×d-Matrix (fixed shots) und
Bootstrap-FSS; A/B ueber das ganze Gitter; Sinter erst nach Issue #42.

## Inkrement 3.4 — vorregistrierte p×d-Sweep-Engine + Wilson/Jeffreys + Bootstrap-FSS  [DONE 2026-11-03, gehaertet 2026-11-04]

Gate-Log `results/qec-sweep-fss.json` (`python -m adaptiverg_qec.qec_sweep --json results/qec-sweep-fss.json`,
~100 s); CI-Job `surface` faehrt es fail-closed. Statistik-Kern `qec_fss.py` (reines numpy/scipy),
Sweep-Engine `qec_sweep.py` (Stim DEM -> PyMatching).

- **Vorregistrierung:** `SweepPlan` friert p-Gitter, Distanzen, rounds=d, Shot-Budget
  (`fixed-shots`, kein datenabhaengiges Stoppen), FSS-Modell, Bootstrap-Groesse und Seed ein;
  SHA-256-Fingerprint im Ergebnis. `verify_result` weist editiertes Gitter, fehlende Zellen,
  abweichende Shots, fremde Seeds, k ausserhalb [0, n] und eine Punktschaetzung, die nicht zu
  einem Refit der Zeilen passt, ab. Zell-Seeds per SHA-256 aus Plan + (d, p); Bootstrap und
  Systematik haben eigene, domain-getrennte Seeds.
- **[KORREKTUR] Noise-Konvention:** Stims `before_round_data_depolarization=p` ist DEPOLARIZE1(p)
  mit X-Marginale 2p/3 und daher NICHT der Kanal der Literatur-Schwelle 2.9 %
  (Wang/Harrington/Preskill 2003: unabhaengige Flips p + Messfehler q=p). Kanal
  `phenomenological-bitflip` ersetzt DEPOLARIZE1(p) **basis-dual** durch X_ERROR(p) (Z-Memory)
  bzw. Z_ERROR(p) (X-Memory). Verbleibende Modellabweichung: Stim flippt auch die finale
  Datenmessung (WHP: letzte Runde perfekt) -> Zeitrand-, keine Kanal-Abweichung.
- **[KORREKTUR 2026-11-04, Selbst-Review]** Die Erstfassung setzte auch auf dem X-Memory
  X_ERROR; der kommutiert mit dem X-Observable, es wirkten nur Messfehler (255 statt ~4300
  Fehler bei d=5, q=0.03, 40k Shots). Die committete Evidenz lief nur auf dem Z-Memory und war
  nicht betroffen; S1 prueft jetzt X/Z-Gleichheit und den alten Kanal als Gegenrichtung.
- **Intervalle:** Wilson, Jeffreys (Brown/Cai/DasGupta 2001), Clopper-Pearson je Zelle;
  `exact_coverage` summiert die Binomial-pmf (kein MC).
- **FSS:** `p_L = A + Bx + Cx^2`, `x=(p-p_th)d^{1/nu}` (WHP 2003), gewichtete LS mit
  Variable Projection (A,B,C linear eliminiert), Multi-Start, chi^2-Guete; parametrischer
  Zell-Bootstrap (gueltig wegen unabhaengiger Zellen) fuer p_th, nu und paarweise Kreuzungen.
- **[LUECKE geschlossen 2026-11-04] Systematik:** der parametrische Bootstrap erfasst nur
  Sampling-Rauschen. `fss_systematics` refittet Distanz-Bins (ohne kleinste / ohne groesste d)
  und ein inneres p-Fenster und bootstrapt jeden Shift GEPAART auf denselben Resamples -- eine
  Teilmenge streut auch ohne Drift (am driftfreien Orakel ~1e-3!), nur ein Shift mit CI ohne
  die 0 zaehlt als Drift. Dazu nichtparametrisches Case-Resampling ueber Zellen.

| Gate | Pruefung | Gemessen |
|---|---|---|
| F1 | Wilson == Score-Test-Wurzeln, Jeffreys == Beta-Quantile | max diff 6.7e-16 |
| F2 | exakte Coverage n=20000, p∈[2e-5,2e-3] | Wilson 0.951, Jeffreys 0.956, CP min 0.953; **Wald 0.798 (min 0.33)** |
| F3 | Repetition-Orakel: CI deckt exaktes p_th=1/2 und den rauschfreien Fit-Grenzwert nu=2.101 ([KORREKTUR 2026-12-02]: nicht den Steigungs-Exponenten 2.070, den der Fit auf endlichem Fenster gar nicht schaetzt) | ja, chi^2-p > 0.01 |
| F4 | Bootstrap-Coverage ueber 100 Replikate gegen den rauschfreien Fit-Grenzwert, zweiseitig | p_th 0.97, nu 0.95 (Band 0.95 ± 3 SD = ± 0.065) |
| F5 | Negativkontrolle ohne Kreuzung | keine Kreuzung, Fit am Rand geflaggt |
| F6 | Systematik am driftfreien Orakel, 20 unabhaengige Datensaetze (vorher: einer) | 2/20 geflaggt, Schwelle <= 3 (familienweise 5 %, Bonferroni ueber die Varianten) |
| F7 | bekannte Drift (Kurven um 0.3/d verschoben) | drop-smallest-d 3/3 Datensaetze signifikant; drop-largest-d 2/3 (geringere Power, nur berichtet) |
| S1 | Konvention + X/Z-Symmetrie + beide Fallen | bit-flip(q) vs depol(3q/2, q) z=−1.18; depol(q) z=27.6; X- vs Z-Memory z=−0.74; X-Flip auf X-Memory z=61.3 |
| S2 | Gitter klammert die Schwelle (p=0.024 faellt, p=0.034 steigt mit d) | ja |
| S3 | Fit adaequat, p_th + CI im Fenster, >= 99 % Refits | **p_th = 0.02912, 95 %-Bootstrap-Perzentilintervall [0.02891, 0.02935]** (nur Schussrauschen; Distanz-/Fenster-Systematik separat, s. S6), nu = 1.19 [1.12, 1.26], chi^2/dof = 0.78 (p=0.73) |
| S4 | externer Anker |p_th − 0.029| <= 0.002 (vorab), CI < 0.033 (optimal) | abs_err = 1.2e-4 |
| S5 | Fingerprint == im Quelltext festgehaltene Konstante `REGISTERED_PLAN_FINGERPRINT`; Replay bitgleich; base_seed+1 anders; Gitter-/Zellen-/Zaehler-/CI-Manipulation abgewiesen; konsistent neu abgeleitetes gekuerztes Gitter NUR durch den externen Fingerprint; zwei Zellen per Replay bestaetigt | ja |
| S6 | Post-hoc-Robustheit: alle Varianten konvergieren im Fenster und im S4-Band; kein Shift signifikant (gepaart, Bonferroni alpha/3) | Varianten 0.02907–0.02925, kein Shift signifikant |

**Gesamt:** p_th = 0.0291 ± 0.0003 (stat ⊕ max. Shift, bewusst konservativ). Paarweise
Kreuzungen (5,7) 0.0292, (7,9) 0.0294, (9,11) 0.0288; eine Finite-Size-Drift ist bei d<=11 und
50k Shots/Zelle NICHT aufgeloest -- das heisst nicht, dass es keine gibt (Power-Grenze s. F7).

**Review 2026-12-02 (unabhaengige Adjudikation von #67).** Der Threshold reproduziert mit
separatem Fit-Code exakt (p_th = 0.02912, nu = 1.186, chi^2 = 14.8/19) und ist unter kubischem
Ansatz und Leave-one-out stabil. Behobene Befunde: (1) `verify_result` pruefte nur
Selbstkonsistenz -- ein gekuerztes Gitter mit neu abgeleitetem Fingerprint/Seeds/FSS-Block lief
durch; jetzt externer Fingerprint + Neuberechnung von Intervallen, chi^2 und Bootstrap-CIs, und
`replay_mismatches` fuer die Zaehler selbst (die keine Datei-Pruefung beweisen kann). (2) Die
Shift-CIs waren unkorrigiert bei drei Varianten -> Bonferroni. (3) F3/F4 massen Coverage gegen
einen Wert, den der Fit nicht schaetzt. (4) Die Drift-Gegenkontrolle teilte bei gleichem Seed den
Zufallsstrom mit dem driftfreien Orakel. Distanz-Bins (`qec_fss_bins.py`, Gate B6): d>=5
0.02912, d>=7 0.02924, Trend +0.00012 [-0.00012, +0.00038] nicht signifikant, Jackknife-
Halbspanne 0.00009 <= quotierte 0.00025 -- die quotierte Unsicherheit deckt die Streuung.

**Ehrlich zur Vorregistrierung:** Gitter und S4-Toleranz wurden vor dem 50k-Lauf festgelegt,
aber nach einem 20k-Shot-Vorlauf an zwei p-Punkten (Kreuzung zwischen 0.026 und 0.030) -- eine
Fensterwahl, kein Tuning des Schaetzers. F6/F7/S6 sind nach der Primaerschaetzung hinzugekommen
(Post-hoc-Robustheit, aendert die Primaerschaetzung nicht). **Claim ceiling:** FSS-supported
bounded simulation fuer GENAU diesen Kanal (Flip p, Messflip p, rounds=d, d<=11,
PyMatching-MWPM; Z-Memory gemessen, X-Memory statistisch gleich); kein L->oo-Beweis, keine
Latenz, keine Hardware-Aussage. nu ist ein effektiver Fit-Parameter, KEIN universeller Exponent.
**Naechster Schritt:** A/B (Standard vs. Correlated MWPM) ueber das ganze Gitter mit
Holm-Korrektur; groessere Distanzen (d=13..17) fuer die Drift-Frage; Circuit-Level-Profile;
Sinter erst nach Issue #42.

## Inkrement 4 — Brueckenschlag zum MCRG-Teil (warum beide im selben Repo)

- Statistical-mechanics mapping: der Surface-Code-Threshold == Phasenuebergang des
  Random-Bond-Ising-Modells (Nishimori-Linie). Die bestehende MCRG-Maschinerie
  (`ising2d`, `mcrg_matrix`, `wolff2d`) kann den **kritischen Punkt** liefern, den
  der Diagnostik-Harness als unabhaengiges Orakel fuer den Decoder-Threshold nutzt.
  Das ist die ehrliche Kohaerenz-Geschichte, die die zwei Repo-Haelften verbindet.

## Akzeptanz / Definition-of-Done je Inkrement

- Lauffaehiger Code + `results/`-Evidenz-Log (AGENTS.md-Pflicht).
- Jede Zahl gegen ein **unabhaengiges** Orakel (geschlossen, Brute-Force oder Literatur).
- Negativ-/Edge-Input-Gates (Silent-Failure-Gate) IM Bau, nicht nachgereicht.
- Reproduzierbar (fixe Seeds). Keine neuen Kern-Dependencies ohne optional-Gate.
- Equalita verifiziert; Marco entscheidet Promotion. Kein Self-Cert.

---
*Coworker Research | QEC-Diagnostik-Harness | Inkrement 1+2 von N | 2026-06-19*
