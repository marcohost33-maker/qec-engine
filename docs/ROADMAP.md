# AdaptiveRG-QEC — Implementierungs-Roadmap

Aus der gehärteten Kernel-Spec v1.0 (5-Phasen-Roadmap, ~16 Wochen). **Status (2026-09-27): Phasen 1–7 als
bounded, orakel-validierte MVP-Inkremente umgesetzt (Details je Phase unten; offene Punkte dort markiert).**
Historischer Stand 2026-06-18: Phase 1 angefangen, Phasen 2–5 offen. Reifegrad dev/Prototyp, nicht release-fertig.

> Hinweis: Diese Roadmap ist aus der Spec extrahiert/zusammengefasst. Vor Implementierung gegen das
> Original `spec/AdaptiveRG_QEC_Engine_Spec_v1_0_hardened.pdf` (§„5-phasiger Research Roadmap") abgleichen
> + verfeinern. Akzeptanzkriterien sind hier als Platzhalter formuliert und vor Phasenstart zu härten.

## Phase 1 — Kern-MCMC + Foster-Lyapunov-Guards  [MVP ANGEFANGEN 2026-06-18]
- Augmentierten Zustand (X×Θ) + stochastischen Treiber implementieren.
- Drift-Bedingung (λ<1 ausserhalb C, b·1_C) als Laufzeit-Guard.
- **Akzeptanz:** geometrische Ergodizität empirisch (TV-Distanz fällt), Guard greift bei Verletzung.
- **MVP-Stand:** A-Kernel (`a_kernel.py`) + conditional-mean Drift-Guard (`drift.py`) implementiert +
  getestet gegen analytisches Transfer-Matrix-Orakel; Guard greift (equilib λ̂<1) UND feuert
  (non-contract λ̂≥1). MVP-Instanz: 1D-Repetition-Code-Ring (`mvp_instance.py`).
  ~~**Offen für volle Akzeptanz:** R-hat-Multichain (Vehtari, Spec §10.1a) + TV-Distanz-Verlauf.~~
  **Erledigt:** R-hat-Multichain in Phase 5; TV-Distanz-Verlauf **exakt** in Phase 7 (s.u., G46/G47).

## Phase 2 — Adaptive Steuerung (Diminishing Adaptation + Containment)
- Lernraten-Schedule η_t = η0/(1+t/T0); Θ auf kompakte Menge (kritischen Punkt ausschliessen).
- **Akzeptanz:** kein AdapFail; Mischzeiten stochastisch beschränkt.
- **[KORREKTUR 2026-10-05, Issue #51]** Der Code bewegte das ZIEL β mit dem summierbaren
  a_t = c/(1+t/T0)² über die ganze Kette, auch in der Produktion. Für 0<a_t<1 gilt
  β_∞ − β* = (β_0 − β*)·Π(1−a_t) ≠ 0 genau dann, wenn Σa_t < ∞: bei c=0.5, T0=1, 0.1→0.8
  bleibt β bei 0.8 − 0.7·sin(π/√2)/(π/√2) ≈ 0.549 stehen. Auch beim Default (T0=100)
  erreicht die Gleitkomma-Iteration β* nie bit-genau (2.5 bzw. 5 ulp darunter, gemessen auf
  fe25191). Andrieu & Thoms (2008) verlangen Σγ=∞ und Σγ^{1+λ}<∞; Roberts & Rosenthal (2007)
  setzen ein festes Ziel voraus. Seither gilt: WARM-UP (adaptiv, nur Kalibration) → FREEZE
  (β := β* per Zuweisung) → FIXED-TARGET BURN-IN → PRODUKTION; Run-Manifest v2 deklariert
  `warmup_steps` und `burn_in` vor dem Lauf. Der Phase-5-Lauf reproduziert unter dem neuen
  Vertrag denselben `result_hash` (4f058f80…) wie das alte Artefakt: β lag dort ab ~t=250
  nur noch ulp neben β*, die Metropolis-Entscheide waren identisch.
- **Stand (Phase 7, 2026-09-27; nachgezogen auf den Freeze-Vertrag 2026-10-07):** für die
  MVP-Instanz exakt belegt — adaptive Randverteilung `μ_{t+1}=μ_t P_{β_t}` konvergiert unter
  WARM-UP → FREEZE (`β:=β*` per Zuweisung) exakt nach `π_{β*}`, selbst beim schlechtesten
  Warm-up-Schedule (c=0.5, T0=1; TV_end < 1e-10); `18.85 ≤ sup_{β∈Θ} t_rel ≤ 19.50` Sweeps
  (rigorose Weyl-Intervallschranke, nicht nur Gitter; Eigenwerte a posteriori
  eingeschlossen, IEEE-754-Standardmodell)
  (Containment), außerhalb Θ divergent (G49; bewiesen über die Engpass-Schranke
  `t_rel(β) ≥ e^{2β}/120`, LPW Thm 13.10 — nicht aus dem Messwert bei β=6 gefolgert). **Gegenrichtung (Defektklasse ohne Freeze,
  Sampler vor #53):** derselbe summierbare Schedule friert β bei
  `β_∞ = β* + (β_0−β*)·Π(1−a_t) ≈ 0.549` ein, TV-Boden 0.088 — Phase 7 hat diesen Defekt
  zuerst beziffert, Issue #51/PR #53 hat ihn im Sampler geschlossen.
  Offen: der Spec-Schedule `η_t = η0/(1+t/T0)` (nicht summierbar) ist im MVP nicht der
  implementierte Warm-up-Schedule (`a_t = c/(1+t/T0)^2`); unter dem Freeze-Vertrag ist das
  nur noch eine Kalibrations-, keine Korrektheitsfrage.

## Phase 3 — RG-Analyse + Jacobian-Extraktion
- Stochastische RG-Map R̂, Fixpunkt-Konsistenz (Bias O(n^−β), β>1/2), hyperbolischer Fixpunkt.
- **Akzeptanz:** ĝ_k → g* in Wahrscheinlichkeit innerhalb Linearisierungsumgebung.
- **Phase-3a [DONE 2026-06-18, Branch `claude/phase3a-akernel-autocorr`]:** skalarer Swendsen-T̂ aus dem
  KORRELIERTEN A-Kernel-MCMC (statt exakt-i.i.d.) + autokorrelations-bewusste Fehlerbalken (`autocorr.py`:
  FFT-ρ via Wiener-Khinchin, τ_int + Wolff-g-Windowing hep-lat/0306017, Binning-Cross-Check, Block-Jackknife
  fürs Verhältnis). Belegt: τ_int>0.5, N_eff<N, σ_korr>σ_iid; T̂ trifft tanh(2K) innerhalb σ_korr (K≤0.7).
  Validiert gegen AR(1)-Orakel + Γ==Binning-Plateau. Gates G13–G18, `results/phase3a-akernel-autocorr.json`.
- **Phase-3b [DONE 2026-06-18, Branch `claude/phase3b-swendsen-matrix`]:** Multi-Operator-Swendsen-MATRIX auf
  dem **2D-Ising-Modell** (nicht-trivialer Fixpunkt `T_c = 2/ln(1+√2) ≈ 2.269`, anders als 1D `T_c=0`).
  `ising2d.py`: vektorisierter Checkerboard-Metropolis (numpy, kein Spin-Loop) + Majority-Rule-Blocking b=2
  (Kadanoff) mit unbiased-deterministischem Tie-Break. `mcrg_matrix.py`: gerade Operatoren (S₁=NN, S₂=NNN,
  S₃=Plaquette); connected-correlation-Matrizen A=⟨S′S⟩_c, B=⟨S′S′⟩_c; **T = A·B⁻¹ via `np.linalg.solve`**
  (keine explizite Inverse); Exponenten y_i = ln|λ_i|/ln 2; Block-Jackknife-Fehler über die Matrix-Pipeline.
  Validiert: 2D-Energie vs exakte L=4-Enumeration (|err|<0.005); A,B symmetrisch/PSD; T·B−A-Residuum ~2e-13;
  **y_t = 0.97 ± 0.01 vs Onsager-Orakel y_t=1** (|err|≈0.035). Gates G19–G23, `results/phase3b-swendsen-matrix.json`.
  **Ehrliche Scope-Grenze:** single-spin Metropolis + 1 RG-Stufe + kleines L → y_t nur GROB (Plausibilität,
  kein Frontier-Wert; Cluster-Algo + Multi-RG = Phase-4). y_h=15/8 (ungerader Sektor) nicht implementiert.

## Phase 4 — Sampling (SNIS) + Surrogate-Beschleunigung + Fehlerbudgets
- Self-Normalized Importance Sampling mit χ²-Divergenz-Varianz-Bound; Surrogate-Drift-Kontrolle.
- **Akzeptanz:** Bias O(1/N) belegt; Surrogate-Drift unter Schwelle.
- **Phase-4 [DONE 2026-06-18, Branch `claude/phase4-wolff-multirg`] — MCRG-Präzision** (adressiert die
  drei vom Cross-Family-Review benannten Schwächen; SNIS/Surrogate bleiben offen):
  1. **Wolff-Single-Cluster-Algorithmus** (`wolff2d.py`): `P_add = 1−e^{−2K}` (web-verifiziert), vektorisierte
     BFS-Cluster-Bildung, rejection-free. Schlägt das kritische Slowing-Down: `τ_int(Wolff) ≪ τ_int(Metropolis)`
     (gemessen ×12–16 @ L=32, |m|-Reihe). Korrektheit: Energie gegen exakte L=4-Enumeration (|err|<0.008),
     Cluster-Fraktion wächst monoton mit K.
  2. **Mehrere RG-Iterationen** (`mcrg_multirg.py`): iterierte Majority-b=2-Stufen (L=32→16→8→4); `y_t(n)`
     konvergiert zum Onsager-Fixpunkt — **bester `|y_t−1| ≈ 0.006`** (3 Seeds) vs Phase-3b 0.035.
  3. **Ungerader (magnetischer) Sektor** → `y_h`: Operatoren `O_1=M`, `O_2=` 3-Spin-L-Cluster (echt ungerade);
     ungerade Swendsen-Matrix `T_h=A·B⁻¹` (rohe Momente); tiefste RG-Iteration **`|y_h − 15/8| ≈ 0.002`**
     gegen Onsager `y_h = 15/8 = 1.875` (web-verifiziert: β=1/8, ν=1 → y_h=d−β/ν).
  - Gates G24–G29, `results/phase4-wolff-multirg.json`. **Ehrliche Scope-Grenze:** Rest-finite-Size-Systematik
    bleibt; **keine** volle `L→∞`-FSS-Extrapolation, **kein** Frontier-Hochpräzisionswert. Keine neuen Deps.

## Phase 5 — Konvergenzdiagnostik + Reproducibility + CLT  [TEIL-DONE 2026-06-19, Branch `claude/qec-phase5-clt-rhat-manifest`]
- Integrierte Autokorrelationszeit τ_int, CLT-Varianz σ²_g; vollständige Reproduzierbarkeit (Seeds/Manifest).
- **Akzeptanz:** CLT empirisch bestätigt; Run reproduzierbar aus Manifest.
- **Teil-vorgezogen (Phase-3a):** τ_int (Wolff Γ-Methode + g-Windowing) + autokorr-Fehler bereits real in
  `autocorr.py` (validiert gegen AR(1)-Orakel).
- **NEU (additiv, keine neuen Deps — nur numpy/scipy):**
  1. **CLT-Varianz σ²_g** (`clt.py`): MCMC-CLT `√N(ḡ_N−E[g]) → N(0, σ²_g)` mit `σ²_g = 2·τ_int·Var(g)`
     (Γ-Methode via `autocorr.py`) UND einem **methodisch unabhängigen zweiten Schätzer** (Overlapping
     Batch Means, Flegal-Jones 2010). **Orakel:** geschlossene AR(1)-Form `σ²_g = σ²_ε/(1−φ)² =
     Var·(1+φ)/(1−φ)` (web-verifiziert, s. SOURCES.md). **Gemessen (`results/phase5-clt-rhat-manifest.json`,
     `ar1_oracle_validation`, φ=0.8, Orakel σ²_g=25.0):** Γ-Schätzer 25.26 (rel.Fehler 0.010), OBM 24.49
     (0.020). **Non-vakuös beidseitig (Gate G34):** korrektes σ²_g deckt das 95%-CI mit Rate 0.937 (~0.95);
     die ABSICHTLICH falsche iid-Annahme (`Var` statt `2τ_int·Var`) UNTERdeckt mit 0.490 (verfehlt 0.95).
  2. **R̂-Multichain** (`rhat.py`): rank-normalized split-R̂ + folded-R̂ + bulk/tail-ESS nach **Vehtari,
     Gelman, Simpson, Carpenter, Bürkner (2021), Bayesian Analysis 16(2), doi:10.1214/20-BA1221**
     (Blom-Rang-Transform → split-chains → between/within → folded um Median; Schwellwert R̂<1.01).
     Auf den A-Kernel-Multichain (M=4) angewandt: **R̂=1.0003, converged, ESS_bulk≈5149**
     (`results/...json`, `multichain_rhat`). **Non-vakuös beidseitig (Gates G35/G36):** gut gemischte
     unabhängige Ketten R̂<1.01; Mittel-Drift → R̂=1.62 (bulk fängt); Skalen-Drift → R̂=1.27
     (folded=1.27>bulk=1.00 — genau der Vehtari-Punkt).
  3. **Run-Manifest** (`manifest.py` + CLI `phase5 --manifest-out/--from-manifest`): JSON mit allen Seeds,
     Parametern (L, n_steps, n_chains, β…), Paket-Versionen (numpy/scipy/python), git-SHA, Plattform.
     **Determinismus-Vertrag:** `--from-manifest` reproduziert den Lauf **byte-identisch** (SHA-256-
     `result_hash`). **Non-vakuös (Gates G37/G38, SLSA-Custody-Lehre):** Round-trip ergibt identischen
     Hash; ein veränderter Seed/n_steps ERGIBT einen anderen Hash (beweist, dass das Manifest den Lauf
     wirklich treibt — kein toter Record).
  - Gates G33–G38 (38/38 [PASS]); Tests `tests/test_clt.py` + `tests/test_rhat.py` + `tests/test_manifest.py`.
  - **Regen:** `python -m adaptiverg_qec.cli phase5 --json results/phase5-clt-rhat-manifest.json --manifest-out results/phase5-manifest.json`.
- ~~**WEITERHIN OFFEN (NICHT erledigt):** SNIS (Self-Normalized Importance Sampling, χ²-Varianz-Bound) +
  Surrogate-Beschleunigung aus Phase-4 bleiben offen; Checkpoint/Restart-Lockfile bleibt offen.~~
  **→ Phase-6 [DONE 2026-08-09] schließt genau diese drei Lücken (s.u.).**

## Phase 6 — SNIS + Surrogate-DA + Checkpoint/Restart-Lockfile  [DONE 2026-08-09, Branch `claude/qec-engine-analysis-improvement-bijszp`]

Schließt die drei seit Phase-4/5 offen deklarierten Punkte in bounded, orakel-validierter Form
(Gates G39–G45; Artefakt `results/phase6-snis-surrogate-checkpoint.json`, regenerierbar via
`python -m adaptiverg_qec.cli phase6 --json results/phase6-snis-surrogate-checkpoint.json`):

1. **SNIS mit χ²-Varianz-Bound (`snis.py`).** Setting bewusst: offene 1D-Ising-Kette, Reweighting
   `K_p → K_t` — dort sind ALLE Größen geschlossen: `1+χ² = [cosh(2K_t−K_p)cosh(K_p)/cosh²(K_t)]^{L−1}`
   (gegen 2⁸-Brute-Force-Enumeration getestet), `ESS/N → 1/(1+χ²)`, führender SNIS-Bias
   `(1+χ²)(tanh K_t − tanh(2K_t−K_p))/N` (Delta-Methode), MSE-Bound `4(1+χ²)/N` für |g|≤1
   (Agapiou/Papaspiliopoulos/Sanz-Alonso/Stuart 2017, Statist. Sci. 32(3), Thm 2.1).
   **Gemessen:** ESS/N-Abweichung < 0.005; `bias·N/c_bias ≈ 0.97` (N=100, 6000 Replikate) bzw.
   `0.65` (N=400, 12000 Replikate, Vorzeichen korrekt); MSE ≤ Bound; Delta-Methoden-Fehler
   kalibriert (0.88–0.97 der empirischen MSE). ESS-Kollaps-Guard beidseitig (χ²≈7e5 → geflaggt).
   **Akzeptanz „Bias O(1/N) belegt": erfüllt** (auf der 1D-Instanz; 2D/RBIM-Targets + Defensive
   Mixture bleiben offen).
2. **Surrogate-Beschleunigung als Delayed Acceptance (`surrogate.py`).** Christen & Fox 2005:
   Stufe-1-Akzeptanz nur mit Surrogat `β̃=β(1+γ)`, Stufe-2-Korrektur exakt → detailed balance
   gegen das exakte π für JEDES Surrogat. **Schärfster Anker:** γ=0 ist BIT-IDENTISCH zum
   Metropolis-A-Kernel (gleicher Philox-Stream, gleiche Flip-Folge). Miskalibrierte Surrogate
   (γ=−0.25/+0.30) treffen das Transfer-Matrix-Orakel (Exaktheit unabhängig von Surrogat-Güte);
   34–42 % weniger Stufe-2-Auswertungen — **Accounting-Größe** (Zahl der Ziel-Auswertungen, die
   ein reales teures Target bräuchte; ΔH wird in diesem Toy ohnehin je Proposal exakt berechnet,
   kein gemessener Speedup). **Surrogate-Drift-Guard** („Surrogate-Drift unter
   Schwelle"): mittlere Log-Diskrepanz je Stufe-2-Eval; hält bei γ=0, feuert bei γ=0.4.
   **Ehrlich:** 1D-Toy, Surrogat nicht real billiger — Korrektheits-Maschinerie, kein
   Speedup-Claim; Kombination mit Diminishing Adaptation offen.
3. **Checkpoint/Restart + Lockfile (`checkpoint.py`).** Philox-Bit-Generator-State JSON-verlustfrei
   serialisiert; Sweep-Loop als EIN gemeinsamer Code-Pfad (`a_kernel.advance_chain`) und
   Post-Processing als EIN Code-Pfad (`manifest.postprocess_multichain`) für direkten UND
   resumierten Lauf. **Determinismus-Vertrag (Gate G44):** Interrupt mitten in einer Kette (auch
   mehrfach) + Resume ⇒ `result_hash` byte-identisch zu `manifest.run()`. Fail-closed (G45):
   O_EXCL-Lockfile (konkurrierende Writer/Resumer → `CheckpointLockedError`; über Laden UND Lauf
   gehalten — kein TOCTOU-Fenster; verwaistes Lock wird NICHT still übernommen),
   SHA-256-Integritäts-Hash (Korruption/inkonsistenter Edit → laut abgewiesen; **unkeyed**:
   Korruptions-Erkennung, KEINE kryptographische Authentifizierung gegen Akteure mit
   Schreibzugriff), atomare Writes, Checkpoints auch an Ketten-Grenzen (Fortschritt bleibt
   auch bei n_steps ≤ checkpoint_every erhalten). **Scope:** Phase-5-Multichain-Lauf;
   2D-Wolff/MCRG-Pipelines nicht gecheckpointet.

**Im selben Inkrement (Audit-Härtung, Korrektheit):** zell-eigene Seeds in `qec_diagnostics`/
`surface_decoder`-Sweeps (vorher teilten alle Zellen einer Kurve denselben RNG-Stream →
rangkorrelierte „Evidenz"); Jeffreys-regularisierte `std_err` (k=0-Zellen waren mit
`n_sigma=0` unfalsifizierbar); `mcrg.validate_swendsen.n_sigma` auf SEM statt Einzel-Seed-std
(vorher √8 zu lax); `rhat`: konstante Ketten mit verschiedenen Mitteln → `R̂=inf`/ESS=0 statt
„converged"; `RunManifest.__post_init__`-Validierung; `rg_map` float64-Erzwingung (Integer-Input
truncated still); G3-Gate verlangt finites λ̂≥1 (nan-Pfad zählt nicht mehr als „gefeuert");
`fit_distance_exponent`/`lambda_suppression` Underflow-Guards; `locate_transition`
Duplikat-p-Guard; Surface-Threshold-Fenster verbreitert (0.09–0.115, 80k Shots/Zelle) +
`crossing_found`-Flag statt stillem NaN.

**Bekannte, BEWUSST nicht in diesem Inkrement gefixte Limitationen (dokumentiert, Follow-up):**
- ~~`ising2d.majority_block_b2`-Tie-Break nicht Z2-äquivariant~~ — **erledigt.** Der Tie-Break
  wählt jetzt einen der vier Original-Spins des 2x2-Blocks, womit `B(-s) == -B(s)` konstruktiv
  exakt gilt (vorher nur im Mittel 50/50). Wie hier vorhergesagt hat der Fix die committeten
  Phase-3b/4-Referenzwerte verschoben: die G32-/`test_fix3_central_values_unchanged`-Werte
  wurden unter dem äquivarianten Tie-Break neu erhoben (Herleitung im jeweiligen Docstring),
  die externen Onsager-Gates G22/G27/G28 blieben unverändert PASS. **Evidenz nachgezogen:**
  die drei Artefakte, die die Blocking-Regel berühren, wurden aus diesem Commit neu erzeugt —
  `results/phase3b-swendsen-matrix.json` (`python -m adaptiverg_qec.mcrg_matrix`, 18 s),
  `results/phase4-wolff-multirg.json` (`python -m adaptiverg_qec.mcrg_multirg`, 135 s) und der
  Gate-Log `results/selftest.json`
  (`python -m adaptiverg_qec.cli --selftest --json results/selftest.json`, 414 s, 45/45 PASS).
  Nur diese drei sind betroffen: `majority_block_b2` wird ausschliesslich von `mcrg_matrix` und
  `mcrg_multirg` aufgerufen. Ein Gate-Log, der eine Transformation beschreibt, die es in diesem
  Commit nicht mehr gibt, wäre irreführend — auch wenn ihn kein Test liest.
- ~~`rbim_nishimori`-Baseline nutzte arithmetische Seeds mit einer deterministischen
  Bond/MCMC-Kollision ab grossem `n_disorder`.~~ **Erledigt 2026-09-19:** auch die historische
  Baseline erzeugt je Disorder-Realisierung jetzt zwei hierarchisch getrennte Streams via
  `SeedSequence([base_seed, d]).spawn(2)`, analog zur bereits gehärteten `rbim_scan.py`.
  Regressionstests decken explizit `d > 10000` ab; negative Seed-Eingaben failen an der Grenze.
- `autocorr.integrated_autocorr_time` klemmt τ_int ≥ 0.5 (für anti-korrelierte Reihen bewusst
  konservativ; jetzt im Code dokumentiert).
- G26 vergleicht τ_int in Update-Einheiten (1 Wolff-Cluster vs 1 Metropolis-Sweep), nicht
  arbeitsnormiert — der ×12–16-Claim ist als solcher zu lesen.

## Phase 7 — Exakte TV-Mischung + adaptive Kette + Containment  [DONE 2026-09-27, Branch `claude/qec-engine-next-steps-coapze`]

Schließt die ältesten offenen Akzeptanzkriterien (Phase 1: „TV-Distanz fällt", Phase 2:
„Mischzeiten beschränkt") mit exakten Orakeln (`mixing.py`; Gates G46–G49; Artefakt
`results/phase7-mixing-tv.json`, regenerierbar via `python -m adaptiverg_qec.cli phase7 --json
results/phase7-mixing-tv.json`):

1. **Exakter Sweep-Kern** `P = P_1^L` des A-Kernels auf `{0,1}^L` (L=6), reversibel geprüft;
   π gegen `ising1d.exact_distribution`/`mean_energy` (1e-15).
2. **Spektral-Sandwich** (Levin/Peres/Wilmer 2017, Kap. 12): `λ*^t/2 ≤ d(t) ≤
   √((1−π_min)/π_min)·λ*^t/2`, Fit-Rate = λ* (<1 %). Gegenrichtung: β=0 → λ*=1, geflaggt.
3. **Echter Sampler im TV-Band** des exakten Kerns (4000 Ketten, Jensen+McDiarmid, δ=1e-6):
   familienweise über alle 13 Looks (Bonferroni, Sol-P0): Ratio 0.54; falscher Kern (β=1.2)
   3.42. L±1 Einzelschritte je Sweep erkennt seit der Codex-Runde ein Ein-Sweep-Paritätstest
   (8.63 / 6.81); Trennschärfe-Grenze dokumentiert (β±12 %, gerade Abweichungen L±2 schwach).
4. **Adaptive Kette exakt**, Containment-Profil `t_rel(β)`, eingefrorene summierbare Adaption
   (T0=1: β_∞=0.549 statt 0.8, TV-Boden 0.088).

**Im selben Inkrement:** Issue #48 geschlossen — `autocorr.tau_int_or_half` ersetzt die
`np.var(x) > 0`-Vorchecks in `mcrg_matrix`/`mcrg_multirg` (NaN lief am #46-Gate vorbei);
`rhat`-folded-Boden als Konstante `16·5e-324` statt `16·spacing(scale)` (kein Überlauf bei DBL_MAX).

**Ehrliche Scope-Grenze:** exakt nur für 2^L ≤ 4096 (1D-Ring); keine Aussage zu 2D/RBIM-Mischung.

## ROADMAP-Inkr.4 — RBIM-Nishimori ↔ MCRG/QEC-Brücke  [DONE 2026-06-19, Branch `claude/qec-inkr4`]

**Der wissenschaftliche Schlussstein, der die Repo-Architektur validiert.** Behauptung des Repos: die
MCRG-Maschinerie (kritische Exponenten, RG-Fixpunkt) misst DASSELBE Objekt wie der QEC-Threshold — also
gehören beide in EIN Repo. Dieses Inkrement liefert den empirischen Beleg über ein **exaktes Mapping**
(Dennis, Kitaev, Landahl, Preskill, *J. Math. Phys.* 43, 4452 (2002), arXiv:quant-ph/0110143):

> Code-Capacity-Threshold des Toric-/Surface-Codes unter unabhängigem Bit-/Phase-Flip-Rauschen `p`
> == Ordnungs-/Unordnungs-Übergang (Nishimori-Multikritischer-Punkt) des 2D ±J RBIM auf der Nishimori-Linie.
> Publizierter Wert: **`p_c ≈ 0.1094` (10.94 ± 0.02 %)**.

- **Implementiert (`rbim_nishimori.py`, additiv, keine neuen Deps):** ±J-RBIM mit quenched Disorder
  (`J=-1` mit Wkt `p`); Nishimori-Bedingung `p = 1/(1+e^{2β})`; **RBIM-generalisierter Wolff-Single-Cluster**
  (`P_add = 1−e^{−2β·J_ij·s_i·s_j}` auf befriedigten Bonds, web-verifiziert) **hybridisiert mit gewichteten
  Checkerboard-Metropolis-Sweeps** (Wolff allein saturiert tief in der FM-Phase: `cf→1`, friert
  Domänenwände ein → Metropolis annealt die Domänenstruktur); **aligned-Start-Ordnungsparameter-Protokoll**.
  Observablen: disorder-gemittelte `[<|m|>]` + Binder-Kumulante; Übergang = steilster `|m|`-Abfall.
- **Korrektheit gegen unabhängige Orakel (KEIN Self-Check):** (a) p=0 RBIM-Energie == homogene
  `energy_per_spin` (byte-genau); (b) **Gauge-Invarianz** `s_i→τ_i s_i, J_ij→τ_iτ_j J_ij` lässt E exakt
  invariant (diff < 1e-12); (c) **exakte L=4-Boltzmann-Enumeration** (2^16 Zustände, voll) trifft E/N und
  ⟨|m|⟩ auch im FRUSTRIERTEN Fall (p>0; dieser Test fing einen Bond-Richtungs-Bug in der Cluster-BFS, der
  bei p=0 unsichtbar war); (d) Stationaritäts-Sektor (G-N5): aligned-Start landet im korrekten FM-Sektor
  (p<p_c, hohes ⟨|m|⟩) bzw. PM-Sektor (p>p_c, relaxiert) — kein Bias.
- **Historische Evidence (pre RNG-fix):** `results/inkr4-rbim-nishimori*.json` enthält
  kleine L=8/12-Scans mit `p*=0.145` bzw. `0.120`. Seit 2026-09-19 werden Disorder- und
  Thermal-Streams korrekt hierarchisch getrennt; ein unterdimensionierter L=8-CI-Scan
  (10 Disorder-Realisierungen, 80 Records) sprang dabei auf `p*=0.155`. Die frühere
  Band-Prüfung gegen `p_c≈0.1094` wurde daher als **statistisch unzureichendes CI-Gate**
  entfernt, nicht durch ein breiteres Toleranzband kaschiert.
- **Aktueller CI-Beleg:** exakte L=4-Boltzmann-Orakel, Gauge-Invarianz, FM-vs-PM-Sektor,
  explizite RNG-Stream-Policy und eine deterministische Prüfung von `locate_transition`.
- **Research-Gate Issue #43:** eigener numerischer Nishimori-`p_c` erst wieder promoten nach
  Multi-L finite-size scaling, deutlich mehr unabhängigen Disorder-Realisierungen,
  dimensionless/Binder-Crossings und Bootstrap-/Disorder-Konfidenzintervallen.
- **Brückenstatus:** das RBIM↔QEC-Mapping ist theoretisch exakt und hält die gemeinsame
  Repo-Architektur fachlich kohärent; ein eigener hochstatistischer p_c-Nachweis ist offen.


## ROADMAP-Inkr.5 — Nishimori-`p_c` Research-Gate (Issue #43)  [DONE 2026-09-25, Branch `claude/qec-engines-next-steps-1b3hne`]

Antwort auf Issue #43: den eigenen numerischen Nishimori-`p_c` nicht aus einem einzelnen kleinen
`|m|`-Scan, sondern mit **Multi-L-Finite-Size-Scaling, Bootstrap-CIs und exakten Orakeln** belegen.
Zwei methodisch unabhängige Wege, beide additiv (keine neuen Kern-Dependencies):

1. **Monte-Carlo-FSS (`rbim_fss.py`).** Über Disorder-Realisierungen vektorisierter
   Checkerboard-Heat-Bath (bis c3a6a9e: Metropolis) mit zwei thermischen Replikas je Realisierung; Observablen
   `U4=[<m^4>]/[<m^2>]^2` und Second-Moment-`xi/L` auf einem dichten p-Gitter
   (0.095–0.125); lokale Crossing-Fits je L-Paar und Collapse-Fit
   `f((p-p_c) L^{1/nu})`; Bootstrap über Realisierungen (Zellen unabhängig geseedet).
   **Exakte Orakel je Zelle:** Nishimori-Energie `[<E>]/N = -2(1-2p)` und Identität
   `[<m^2>]=[<q^2>]`. **Thermalisierungs-Zertifikate:** Bracket hot-vs-aligned auf
   identischen Bonds (der aligned Start ist das Gauge-Bild der *planted* Konfiguration →
   `m^2` relaxiert von oben, hot vergröbert von unten) plus Verdopplungstest (Burn-in b vs b/4).
   **Gemessen (`results/rbim-nishimori-fss-mc.json`, L=6/8/10/12, 1000 Realisierungen je Zelle,
   28 Zellen; [KORREKTUR 2026-12-02] neu erzeugt mit dem Heat-Bath-Kern — das zuvor committete
   Artefakt stammte noch vom Metropolis-Kern vor c3a6a9e):** alle Orakel |z|<2.3; Bracket
   hot/aligned L=12 bei 16000 Sweeps: |z|≤1.2; Fenster-Vergleich 4000 vs. 16000 Sweeps auf
   derselben Kette: z=3.5 bei p=0.095, z=1.5 bei p=0.110 — 4000 Sweeps reichen bei L=12 nicht,
   die Produktionsläufe nutzen 16000 (gestützt durch das Bracket, nicht durch die Orakel).
   Collapse `xi/L`: **`p_c = 0.1100 [0.1076, 0.1123]`, `nu = 1.40 [1.08, 1.89]`**
   (χ²/dof 0.88); `U4`: `p_c = 0.1112 [0.1088, 0.1139]`, `nu = 1.28 [0.96, 1.93]`
   (χ²/dof 0.83) — konsistent mit Hasenbusch et al. 2008 (`0.10919(7)`, `nu = 1.53(4)`).
   Paarweise Crossings sind bei diesen L breit; für das Paar 10–12 existiert in den
   Punktdaten KEINE Kreuzung im Fenster (`p_cross = null`, 25–40 % Bootstrap-Ausfälle) — die
   Crossing-CIs sind bedingt auf „Kreuzung gefunden" und daher bei hohem Ausfallanteil zu eng.
   **Negativ-Resultat (dokumentiert, nicht kaschiert):** für L≥16 konnte Single-Spin-Metropolis
   innerhalb des Budgets KEIN Gleichgewicht zertifizieren — der aligned Start driftet zwischen
   4000/16000 Sweeps (L=16) bzw. 10000/40000 (L=24) noch systematisch (U4 +0.02 je 4x),
   der hot Start liegt bei L=24 nach 10000 Sweeps noch 7.7σ darunter. Der RBIM-Wolff-Cluster
   hilft am Nishimori-Punkt nicht (Cluster = 99.4 % des Gitters, d.h. globaler Flip).
2. **Exakter ML-Decoder per Transfer-Matrix (`planar_ml.py`).** Coset-Wahrscheinlichkeit des
   planaren Surface-Codes = RBIM-Zustandssumme auf der Nishimori-Linie; der ML-Decoder vergleicht
   `Z(E)` und `Z(E Xbar)` EXAKT (Zeilen-Transfer-Matrix, `2^(d-1)` Zustände) — jedes thermische
   Mittel ist exakt, es gibt **kein Thermalisierungsproblem**, nur Disorder-Sampling.
   Gepaart auf identischen Samples gegen PyMatching-MWPM. Orakel: log Z == Brute-Force-
   Coset-Enumeration (d=2..4, |Δ|<1e-10), exakte d=3-ML-Rate aus allen 2^13 Fehlern.
   **Gemessen (`results/planar-ml-threshold.json`, d=5/7/9/11/13, p=0.095–0.125,
   200k/200k/100k/50k/25k Samples je Zelle, 0 Gleichstände):** ML-Collapse
   **`p_c = 0.1084 [0.1078, 0.1089]`, `nu = 1.55 [1.46, 1.65]`** (χ²/dof 1.30); die paarweisen
   Crossings mit d=13 enthalten den Literaturwert in ihren 95 %-Bootstrap-Perzentilintervallen (nur Schussrauschen, bedingt auf „Kreuzung gefunden"; 5–13: 0.1093 [0.1079, 0.1103],
   7–13: 0.1091 [0.1075, 0.1106], 9–13: 0.1101 [0.1077, 0.1122]). **Ehrlich:** der Collapse in
   führender Ordnung (ohne Korrektur-zum-Scaling-Term) liegt ~0.0008 unter `0.10919(7)` und
   schließt ihn knapp aus — bei d≤13 mit offenen Rändern erwartbar; `nu` trifft `1.53(4)`.
   Gepaarter Baseline-Vergleich: MWPM-Collapse `p_c = 0.1028 [0.1023, 0.1034]` (Literatur ≈0.103),
   `nu = 1.50`; ML ist in **allen 35 Zellen** gepaart besser (z ≥ 11.8), die Threshold-Lücke
   ML−MWPM = 0.0056 ist vergleichbar mit der Literaturlücke 0.1092−0.103 ≈ 0.006.

- **Claim-Tier:** „FSS-supported simulation, small L/d" — keine Kontrolle von
  Korrekturen-zum-Scaling, kein Frontier-Wert; Literaturwerte sind Anker, keine Unit-Tests.
- **Regen:** `python -m adaptiverg_qec.rbim_fss --Ls 6 8 10 12 --n-disorder 1000 --n-records 1000
  --n-skip 2 --burn-in 6:2000 8:4000 10:8000 12:16000 --bracket-ps 0.095 0.110 --json
  results/rbim-nishimori-fss-mc.json` (≈20 min, 3 Kerne) und `python -m adaptiverg_qec.planar_ml`
  (braucht `[surface]` für die MWPM-Paarung; `--no-mwpm` sonst).
- **Adjudikation 2026-12-02 (`qec_fss_bins.py`, Gates B1–B6, `results/qec-fss-distance-bins.json`).**
  Unabhängiger Refit (`qec_fss`, quadratisch, Variable Projection) reproduziert den ML-Collapse
  (0.10839, Δ < 1 Bootstrap-SE). [KORREKTUR] Das CI `[0.1078, 0.1089]` ist NUR statistisch:
  Distanz-Bins d≥5/7/9 liefern `0.10839 [0.10793, 0.10890]` / `0.10888 [0.10809, 0.10962]` /
  `0.10969 [0.10826, 0.11122]` (monoton steigend), gepaarter Trend `+0.0013 [−0.00005, +0.0028]`
  (nicht signifikant), Leave-one-distance-out-Halbspanne 0.00035, stat ⊕ max. Shift
  `0.1084 ± 0.0007`. Der Literaturwert liegt im CI des größten Bins, nicht im All-d-CI; die
  frühere Formulierung „schließt ihn knapp aus" ist damit zurückgenommen. MWPM analog:
  `0.10289 / 0.10352 / 0.10369`, ± 0.0008.
- **Offen (Stand 2026-12-02; Erledigung siehe Inkr.6):** Crossing-CIs unbedingt machen (Ausfälle zählen); Standardfehler von `U4`/`xi/L` je
  Zelle ins JSON; Bracket auch für L<L_max; größere L im MC nur mit besserem Sampler (Parallel Tempering oder exaktes planares
  Sampling); größere d im ML-Pfad nur approximativ (MPS, Bravyi/Suchara/Vargo 2014);
  Korrekturen-zum-Scaling-Fit.

---
*Coworker Research | aus AdaptiveRG-QEC Spec v1.0 hardened | Inkr.4 (Brücke) DONE 2026-06-19*

## ROADMAP-Inkr.6 — Reaudit #77/#78, exakter Decoder bis d=31, Korrekturen zum Scaling  [2026-12-23, Branch `claude/qec-engine-analysis-88uztw`]

1. **Fail-closed-Schätzer (#77).** Ein Collapse aus einem einzigen Fehlerereignis wurde als
   Schwelle ausgegeben (15 von 15 geprüften Einzelereignis-Lagen). Jetzt verweigern: Parameter am
   Rand, nicht konvergierter Optimierer, nicht identifizierbares Design, zu wenig gemessene Raten
   (0/15). Die Randprüfung allein ließ 2/15 durch. Positivkontrolle: der committete Collapse
   wird mit 400/400 Refits bitgleich reproduziert. Relativierung: der alte Rangtest war bei
   entartetem Polynomblock zu streng, nicht zu lasch.
   **[KORREKTUR 2026-12-26, Review zu PR #81]** Das reichte nicht: Bei Raten OHNE Abhängigkeit von d
   landete der Punktfit gelegentlich im Fenster, und `planar_fss.analyse_threshold` meldete
   eine Schwelle (flach 10/12, nur p-abhängig 12/12 Datensätze), obwohl fast alle Refits verweigert
   waren. Beide Schätzer verlangen jetzt ein endliches unbedingtes 95-%-Intervall, d. h. höchstens
   ~2.5 % verweigerte Refits (`refits_refused`). Danach 0/1380 falsche Schwellen (flach, nur
   p-, nur d-abhängig). Preis: `planar_ml` verweigert echte Daten bei 1000 Schuss je Zelle in 30/40
   Fällen, bei 5000 und 50000 in 0/40; `planar_fss` bei 5000 in 2/8, ab 20000 in 0/8.
   Registriertes Ergebnis unverändert (400/400 Refits je Modell).
2. **Exakte Statistik (#78).** Gepaarte Differenz mit exakter Varianz auch bei Gleichständen
   (multinomial), Ausfälle nach Grund gezählt, unbedingte Worst-Case-Intervalle, Standardfehler
   von `U4`/`xi/L` je Zelle, Bracket für alle L, `n_boot`- und Duplikat-Prüfung.
   Kleinbefund: einzelne committete Crossing-CIs in `planar-ml-threshold.json` weichen vom
   heutigen Code um ~1e-5 ab, weil #76 die Nullbehandlung nach der Erzeugung änderte.
3. **Exakter ML-Decoder in Polynomialzeit (`planar_fermion.py`).** Freie Fermionen statt `2^(d-1)`
   Zustände; Orthogonalitätsdefekt je Sample (Abbruch > 1e-9), seit 2026-12-26 auch Abbruch bei `|r| > 1`
   (kam nur für p < 1e-9 vor). Beides sind notwendige Bedingungen, keine Fehlerschranke: bei
   p = 1e-3, d = 9 wurden Fehler in r bis 1e-6 gemessen, um p = 0.1 dagegen ~1e-15. Alle 35 Zellen der
   alten Tabelle mit identischen Zählern reproduziert, gegen 50-stellige Arithmetik ~2e-16.
4. **Registrierter Lauf d=5–31 (`planar_fss.py`).** Plan, Modelle und Mittelungsregel per
   Fingerprint fixiert und vor der Datennahme an künstlichen Daten kalibriert. Ergebnis, Gates
   P1–P7 alle PASS (`results/planar-fss-d31.json`): ML `p_c = 0.10929 ± 0.00018`,
   `nu = 1.56 ± 0.04`; MWPM `0.10288 ± 0.00011`, `nu = 1.48 ± 0.04`; keine Gleichstände.
   Führende Ordnung auf allen d: P = 0.007 für ML, verworfen.
   **Post hoc** (`results/planar-fss-d31-robustness.json`): sieben Varianten (Polynomgrad,
   Fenster, Distanz-Teilmengen) geben ML 0.10911–0.10929, MWPM 0.10249–0.10304. Abdeckung des
   95 %-Intervalls: ML 0.84–0.99, MWPM 0.85–0.97, am schlechtesten bei ω = 0.7; ein Fit führender
   Ordnung mit rein statistischem Fehler deckt für ML praktisch nie (≤ 0.001).
5. **RBIM-Monte-Carlo mit float64-Kern.** Gleiche Seeds und Parameter
   (`…-mc-float64.json`): im Mittel < 0.1 Standardfehler Verschiebung, `xi/L`-`p_c`
   0.1100 → 0.1103; der float32-Fehler war hier folgenlos. **[KORREKTUR]** Dieser Lauf ist bei L=12
   NICHT äquilibriert (z = 3.07 bei p=0.095, kombiniert 3.56). Auf denselben Bonds schließt
   sich das Bracket mit vierfachem Burn-in. Der Folgelauf `…-mc-float64-long.json`
   (4000/16000/32000/64000 Sweeps; die Wahl fiel NACH diesem Befund) ist für alle L zertifiziert:
   `xi/L` `p_c = 0.1095 [0.1067, 0.1122]`, `U4` `0.1103 [0.1072, 0.1129]`.
   „Zertifiziert" heißt: bei 1000 Realisierungen kein Rückstand auflösbar.

**Offen:** ω an der Primärquelle prüfen (arXiv war aus der Arbeitsumgebung nicht erreichbar);
L≥16 im MC nur mit besserem Sampler (Parallel Tempering); MWPM liegt 1.5
kombinierte Fehler unter dem Literaturwert 0.1031(1) (die Teilmenge d=7,11,17,25 gibt
0.1025 ± 0.0003), das ist nicht aufgeklärt; Sinter + sequential
stopping (#42); Echtzeit-Profiling; qLDPC-Adapter; Übertragung auf Circuit-Level-Rauschen.
