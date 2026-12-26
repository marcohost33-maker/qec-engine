# results/ — Gate-Logs (Evidenz)

AGENTS.md verlangt Evidenz hier (keine Physik-/Status-Claims ohne Gate-Log).

- `selftest.json` — JSON-Gate-Log des letzten lokalen `adaptiverg-qec selftest`-Laufs
  (49 Gates, je gegen ein unabhängiges Orakel; G9–G12 = Phase-2 Swendsen-MCRG,
  G13–G18 = Phase-3a autokorr-Fehler, G19–G23 = Phase-3b 2D-Ising-Swendsen-MATRIX,
  G24–G32 = Phase-4 Wolff/Multi-RG, G33–G38 = Phase-5 CLT/R̂/Manifest,
  G39–G45 = Phase-6 SNIS/Surrogate-DA/Checkpoint, G46–G49 = Phase-7 exakte TV-Mischung).
  Reproduzierbar via:

  ```bash
  adaptiverg-qec selftest --json results/selftest.json
  ```

- `phase3b-swendsen-matrix.json` — Phase-3b-Validierung: Multi-Operator-Swendsen-MATRIX
  `T = A·B⁻¹` auf dem 2D-Ising-Modell bei `K_c`; thermischer Exponent `y_t = ln λ_max/ln 2`
  vs. exaktes Onsager-Orakel `y_t = 1` (3 Seeds, Block-Jackknife-Fehler). **Ehrlich grob**
  (single-spin Metropolis + 1 RG-Stufe → kritisches Slowing-Down). Reproduzierbar via:

  ```bash
  python -m adaptiverg_qec.mcrg_matrix   # schreibt results/phase3b-swendsen-matrix.json
  ```

- `qec-diagnostics-rep-code.json` — **QEC-Diagnostik (Inkrement 1):** logische Fehlerrate
  `p_L` vs. physikalische Fehlerrate `p` fuer den n-Bit-Repetition-Code (unabhaengiger
  Bit-Flip-Kanal, Majority-Vote-Decoder). Monte-Carlo (200 000 shots/Zelle, seed=2026)
  gegen das exakte Binomial-Orakel `p_L(n,p) = Σ_{k>n/2} C(n,k) p^k (1-p)^{n-k}`; jede
  Zelle traegt `p_L_mc`, `std_err`, `p_L_exact`, `n_sigma`. Pseudo-Threshold `p*=1/2`.
  Reproduzierbar via:

  ```bash
  python -m adaptiverg_qec.qec_diagnostics   # schreibt results/qec-diagnostics-rep-code.json
  ```

- `qec-sweep-fss.json` — **Inkrement 3.4:** vorregistrierter p×d-Sweep (phenomenological
  bit-flip, Rotated-Surface-Memory, rounds=d, d∈{5,7,9,11}, 50k Shots/Zelle) mit
  Wilson/Jeffreys/CP-Intervallen und Bootstrap-FSS; Gates F1–F5 (Statistik gegen geschlossene
  Orakel, inkl. Systematik-Werkzeug beidseitig F6/F7) und S1–S6 (Konvention + X/Z-Symmetrie,
  Klammerung, Fit, Literaturanker, Vorregistrierung, Post-hoc-Robustheit).
  Reproduzierbar via (braucht `[surface]`):

  ```bash
  python -m adaptiverg_qec.qec_sweep --json results/qec-sweep-fss.json
  ```

- `phase2-swendsen.json` — Phase-2-Validierungstabelle: Swendsen-MCRG-Schätzer
  T̂(K) vs. analytisches Orakel tanh(2K) über 4 K-Werte, 8 Seeds, mit
  Multi-Seed-Fehlerbalken (std/SEM) und n_sigma. Reproduzierbar via:

  ```bash
  python -m adaptiverg_qec.mcrg   # schreibt results/phase2-swendsen.json
  ```

- `phase6-snis-surrogate-checkpoint.json` — **Phase-6:** SNIS gegen geschlossene
  χ²/ESS/Bias-Orakel der offenen 1D-Ising-Kette, Delayed-Acceptance-Surrogat
  (Exaktheit + Drift-Guard) und Checkpoint/Restart-Demo (byte-identischer
  `result_hash`). Reproduzierbar via:

  ```bash
  adaptiverg-qec phase6 --json results/phase6-snis-surrogate-checkpoint.json
  ```

- `phase7-mixing-tv.json` — **Phase-7:** exakte TV-Verläufe des A-Kernels (Ring L=6)
  im Spektral-Sandwich, echter Sampler im TV-Band des exakten Kerns, exakte
  Randverteilung der adaptiven Kette (ohne Freeze: eingefrorene summierbare Adaption als
  Defektklasse; mit Freeze-Vertrag #51: Konvergenz nach π_target) und
  Containment-Profil `t_rel(β)`. Seit der Sol-/Codex-Runde (PR #49): familienweises Band
  (`empirical_sampler.family_delta`, `n_looks`, `per_look_delta`,
  `multiplicity_method`), gemessener Orakel-Fehler (`stationary_oracle`), rigorose
  Eingrenzung `containment.sup_t_rel_on_theta` (mit `eigen_enclosure_radius_max`,
  `exp_rel_err_max_measured`, `assumptions`) und je Kern `similarity_asymmetry`. Band und
  Ein-Sweep-Parität tragen eigene Urteile (`empirical_sampler.pass`,
  `empirical_sampler.parity_step_check`); `phase7` endet mit Exit 1, wenn eines reisst.
  Reproduzierbar via:

  ```bash
  adaptiverg-qec phase7 --json results/phase7-mixing-tv.json
  ```

- `qec-multiround-evidence.json` — **Inkrement 3.1–3.3:** Gate-Log Q1–Q10 für die
  Multi-Round-Baseline, den Manifest-v2-Pfad und den gepaarten Decoder-A/B (Standard- vs.
  Correlated-MWPM auf identischen Shots). Braucht `[surface]`. Reproduzierbar via:

  ```bash
  python -m adaptiverg_qec.qec_evidence --json results/qec-multiround-evidence.json
  ```

- `rbim-nishimori-fss-mc.json` — **Issue #43, Weg 1 (Monte Carlo):** Multi-L-FSS des 2D-±J-RBIM
  auf der Nishimori-Linie (L=6/8/10/12, 7 p-Werte, 1000 Realisierungen je Zelle). Je Zelle
  `U4`, `xi/L`, exakte Nishimori-Orakel (Energie, `[m^2]=[q^2]`) mit z-Scores, τ_int;
  Bracket hot/aligned + Verdopplungstest bei L=12; paarweise Crossings + Collapse `(p_c, nu)`
  mit Bootstrap-CIs; Umgebung/Seeds/Claim-Tier. Reproduzierbar via:

  ```bash
  python -m adaptiverg_qec.rbim_fss --Ls 6 8 10 12 --n-disorder 1000 --n-records 1000 --n-skip 2 \
      --burn-in 6:2000 8:4000 10:8000 12:16000 --bracket-ps 0.095 0.110 \
      --json results/rbim-nishimori-fss-mc.json
  ```

  Stand 2026-12-02: mit dem Heat-Bath-Kern neu erzeugt (das vorige Artefakt stammte vom
  Metropolis-Kern); striktes JSON (nicht existierende Kreuzung = `null`). `git_sha` im Artefakt
  ist der Merge-Commit `cffebb8`; der Arbeitsbaum enthielt zusätzlich die damaligen
  Review-Änderungen an `rbim_fss.py` (nur Metadaten/Validierung, kein Sampler-Code).
  **Erzeugt mit dem float32-Kern:** Commit `2d8e326` (2026-12-04) stellte danach Flip-Tabelle
  und Zufallszahlen auf float64 um (der float32-Zug flippte seltene s·h=4-Plätze mit 2^-24 statt
  der wahren Wahrscheinlichkeit, z. B. 5.7-fach bei p=0.01). Die Wirkung im Fenster
  p=0.095–0.125 ist seit 2026-12-23 gemessen (nächster Eintrag): im Mittel < 0.1 Standardfehler.
  Dieses Artefakt bleibt als float32-Stand erhalten.

- `rbim-nishimori-fss-mc-float64.json` — gleiche Seeds/Parameter mit dem float64-Kern, dazu
  Brackets für alle L (`--bracket-Ls 6 8 10 12`). **Nicht äquilibriert bei L=12** (Bracket
  z = 3.07 bei p=0.095): Vergleichsstück zum float32-Stand und Negativkontrolle für
  `equilibration_verdict`, nicht als `p_c`-Evidenz verwenden.

- `rbim-nishimori-fss-mc-float64-long.json` — **aktuelle MC-Evidenz:** vierfacher Burn-in
  (L=6: doppelt), alle L zertifiziert (|z| ≤ 1.2). Beide Läufe von Commit `645e6fa`, daher noch ohne
  den Schlüssel `equilibration_verdict` (aus den Brackets berechenbar). Der Nebenfit
  `u4`/`drop_smallest_L` steht dort als `estimated`, hat aber 15/400 verweigerte Refits und kein
  unbedingtes Intervall (`null`); nach der Regel vom 2026-12-26 gilt er als unbestimmt. ~60 min, 2 Kerne:

  ```bash
  python -m adaptiverg_qec.rbim_fss --Ls 6 8 10 12 --n-disorder 1000 --n-records 1000 --n-skip 2 \
      --burn-in 6:4000 8:16000 10:32000 12:64000 --bracket-ps 0.095 0.110 \
      --bracket-Ls 6 8 10 12 --n-boot 400 --json results/rbim-nishimori-fss-mc-float64-long.json
  ```

- `planar-ml-threshold.json` — **Issue #43, Weg 2 (exakt):** ML-Decoder des planaren
  Surface-Codes per Transfer-Matrix (exakte RBIM-Zustandssummen) gepaart gegen PyMatching-MWPM
  auf identischen Samples, d=5..13; Fehlerraten mit Jeffreys-Fehlern, gepaarte Differenz
  MWPM−ML, Crossings + Collapse für beide Decoder. Reproduzierbar via (braucht `[surface]`):

  ```bash
  python -m adaptiverg_qec.planar_ml --json results/planar-ml-threshold.json
  ```

  In PR #76 nicht neu erzeugt (Zähler unverändert). Der Collapse ist heute bitgleich
  reproduzierbar; einzelne Crossing-CIs weichen um ~1e-5 ab (Nullbehandlung seit #76).

- `planar-fss-d31.json` — **registrierte Schwellenanalyse d=5–31** (81 Zellen, 24.75 Mio.
  gepaarte Samples, Gates P1–P7, Commit `6ca51c4`). Braucht `[surface]`, ~95 min auf 3 Kernen.
  Die CI rechnet Fits, Intervalle und Gates aus den committeten Zählern neu:

  ```bash
  python -m adaptiverg_qec.planar_fss --workers 3 --json results/planar-fss-d31.json
  python -m adaptiverg_qec.planar_fss --reanalyse results/planar-fss-d31.json --json results/planar-fss-d31-ci.json
  ```

- `planar-fss-d31-robustness.json` — Post-hoc-Prüfung dazu (nicht registriert, ändert keine
  Hauptzahl): sieben Analysevarianten und Abdeckung am Arbeitspunkt (1000 Datensätze je ω):

  ```bash
  python -m adaptiverg_qec.planar_fss --robustness results/planar-fss-d31.json --workers 3 \
      --json results/planar-fss-d31-robustness.json
  ```

- `qec-fss-distance-bins.json` — **Adjudikation der Threshold-CIs (Gates B1–B6):**
  Distanz-Bins (`d >= d_min`), gepaarter Bootstrap-Trend, Leave-one-distance-out-Jackknife und
  Bonferroni-korrigierte Ein-Schritt-Shifts auf den COMMITTETEN Zählern von
  `planar-ml-threshold.json` (ML + MWPM) und `qec-sweep-fss.json`; SHA-256 der Eingaben im
  Artefakt. Keine neuen Shots, reines numpy/scipy. Reproduzierbar via:

  ```bash
  python -m adaptiverg_qec.qec_fss_bins --json results/qec-fss-distance-bins.json
  ```

- `inkr4-rbim-nishimori*.json` — **historisch** (Einzel-L-`|m|`-Scan vor der RNG-Härtung);
  kein aktueller `p_c`-Nachweis, s. Issue #43 und die beiden Artefakte oben.

Die SHA-256 dieser Logs ist lauf-spezifisch (Zeitstempel/Elapsed) und wird daher nicht
in SOURCES.md gepinnt — die Reproduktion erfolgt durch erneuten Lauf. CI lädt zusätzlich
`results/selftest-ci.json` als Artefakt hoch.
