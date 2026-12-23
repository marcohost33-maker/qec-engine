# AdaptiveRG-QEC Engine

[![ci](https://github.com/marcohost33-maker/qec-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/marcohost33-maker/qec-engine/actions/workflows/ci.yml)
[![pip-audit](https://github.com/marcohost33-maker/qec-engine/actions/workflows/pip-audit.yml/badge.svg?branch=main)](https://github.com/marcohost33-maker/qec-engine/actions/workflows/pip-audit.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python >= 3.12](https://img.shields.io/badge/python-%E2%89%A5%203.12-blue.svg)](pyproject.toml)

**English summary:** AdaptiveRG-QEC is a research prototype of a Monte-Carlo /
Monte-Carlo-renormalization-group (MCRG) verification harness for
quantum-error-correction thresholds. Some gates compare against an independent
closed-form or exact oracle (for example the Onsager exponents, a transfer-matrix
or exact total-variation reference, scipy's exact binomial test); others are
consistency checks, directional negative/positive controls or empirical
comparisons. The Phase-5 run and the QEC manifest-v2 path replay bit-identically
from a run manifest on the same platform build (the Stim shots for a given seed differ
between Windows and Linux on the same x86_64 CPU, measured 2026-11-16). It is not a frontier threshold tool and not release-ready. The
documentation is in German; see [Schnellstart](#schnellstart) to run it.

> **Status (Stand 2026-10-12):** Prototyp eines MCMC/MCRG-Verifikations-Harness für QEC-Schwellen —
> teils gegen exakte Orakel geprüft, teils über Konsistenz-, Kontroll- und empirische Gates;
> Phase-5- und Manifest-v2-Läufe bit-reproduzierbar auf demselben Plattform-Build (Stim zieht
> mit demselben Seed unter Windows andere Shots als unter Linux, gemessen 2026-11-16); kein Frontier-Tool. Umgesetzt sind die Inkremente
> Phase 1 bis 7 und die QEC-Diagnostik (Inkrement 1 bis 3) in begrenzter, gate-geprüfter Form; der Selftest
> umfasst 49 Gates. Offen sind u. a. MMD-Drift und Defensive Mixture (Tabelle unten).
> Entwicklungsstand `0.5.0.dev0`, letztes Release `v0.4.0` (2026-06-19). **Schnellstart:** [unten](#schnellstart).

**Spec + Phase-1-MVP.** Eine *Adaptive Renormalization-Group + Quantum-Error-Correction* Simulation-Engine:
integriert stochastische Dynamik, adaptive Steuerung, Sampling, RG-Analyse, Surrogate-Beschleunigung und
Stabilitäts-Guards. Coworker-Research Säule 3 (Physik/Methodik).

> **Ausgangsstand Phase 1 (2026-06-18, historisch):** Die gehärtete Theorie (`spec/`) liegt vor; ein **bounded Phase-1-MVP**
> (`src/adaptiverg_qec/`, Version = `adaptiverg_qec.__version__`, einzige Quelle) implementiert den MCMC-A-Kernel mit Foster-Lyapunov-Guard
> einen MCRG-C-Kernel und einen Swendsen-MCRG-Schätzer (skalare sample-geschätzte R̂). Reifegrad **dev/Prototyp** — nicht release-fertig, nicht selbst-zertifiziert.
> Was MVP-real vs. offen ist, steht unten und in `src/adaptiverg_qec/mvp_instance.py`.

## Was dieses Tool IST — und was NICHT (Positionierung)

Dieses Tool ist ein **Diagnostik- und Verifikations-Harness mit rigorosen Konvergenz-Guards**, KEIN
Frontier-Threshold-Tool. Die Einordnung ehrlich:

- **"Adaptive RG-QEC" ist eine interne Neu-Prägung** dieses Projekts — **kein etabliertes Forschungsfeld.**
  "RG" meint hier *Threshold-Bestimmung über kritische Exponenten* (MCRG-artig), **NICHT** den
  *RG-Decoder* à la Duclos-Cianci & Poulin (2010), der ein eigenständiges, unverwandtes Konzept ist.
- **SOTA für Präzisions-Thresholds liegt anderswo:** Tensor-Network/MPS-Kontraktion des statistical-mechanics
  mapping (Bravyi, Suchara & Vargo, *Phys. Rev. A* 90, 032326, 2014) liefert die genauesten Schwellen.
  Der hier verfolgte MCMC + MCRG-Ansatz ist **inkrementell**, nicht SOTA für Schwellen-Präzision.
- **Stärke des Harness:** mathematisch sauber verifizierte *Maschinerie* — Foster-Lyapunov-Drift als
  Laufzeit-Guard, Complex-Step-Jacobian gegen analytische Orakel, bit-exakte Reproduzierbarkeit,
  Negativ-/Edge-Input-Gates. Jede Zahl wird gegen ein **unabhängiges** Orakel geprüft, nicht gegen sich selbst.

### Architektur-Entscheid: MCRG + QEC-Diagnostik bleiben EIN Repo (2026-06-19)

Die zwei Hälften des Repos — (A) die **MCRG-Maschinerie für kritische Exponenten**
(Ising/Onsager, Wolff/Swendsen, `mcrg_*`) und (B) die **QEC-Code-Diagnostik**
(`qec_diagnostics` / `qec_fit_diagnostics`: p_L-vs-p, Distanz-Exponent, Pseudo-Threshold,
Lambda) — sind **kein thematischer Bruch**, sondern ein kohärentes Programm: der
**QEC-Threshold ist über das RBIM-Nishimori-Mapping** (Dennis, Kitaev, Landahl, Preskill,
*J. Math. Phys.* **43**, 4452, 2002) ein **Phasenübergang im random-bond Ising-Modell** —
genau die Art Phasenübergang, die die MCRG/kritische-Exponenten-Maschinerie misst. **Wichtig
(Status):** die bestehende `mcrg_*`-Maschinerie misst bislang das *uniforme* 2D-Ising
(`ising2d.py`); die RBIM-Nishimori-Brücke wird durch **Inkr.4 (`rbim_nishimori.py`)** konkret
realisiert — sie lokalisiert den Übergang bei `p*≈0,12` (L=12) vs publiziertem `p_c≈0,1094`
und verschweisst damit beide Hälften empirisch.

**Entscheid (Kohärenz/Korrektheit + Effizienz/Produktivität): NICHT splitten.** Ein Split
würde die physikalische Brücke zerschneiden und CI/Spec/Provenienz unnötig duplizieren;
die gemeinsame `spec/`-Schicht ist die Wurzel beider Hälften. Sollte Inkr.4 wider Erwarten
zeigen, dass die Brücke nicht trägt, wird der Split neu bewertet (Pre-Mortem dokumentiert).

### Gültigkeitsgrenzen

- Die Phase-1-**MVP-Instanz** ist der **1D-Repetition-Code-Ring** (= 1D-Ising). Der hat `T_c = 0`, also
  **keinen endlichen Threshold** und keinen nicht-trivialen 2D-Exponenten. Das MVP demonstriert die
  **Korrektheit der Maschinerie** gegen geschlossene analytische Orakel — es liefert **keinen** physikalischen
  Frontier-Wert.
- **Phase-3b bringt das 2D-Ising-Modell** (`T_c = 2/ln(1+√2) ≈ 2.269`, nicht-trivialer Fixpunkt) und
  die volle **Multi-Operator-Swendsen-MATRIX**. Der thermische Exponent `y_t` wird gegen das **exakte
  Onsager-Orakel `y_t = 1`** geprüft — aber **auf Plausibilitäts-Niveau, NICHT als Frontier-Wert**:
  Single-Spin-Metropolis nahe T_c hat kritisches Slowing-Down, kleines L + 1 RG-Stufe → `y_t` ist GROB
  (`y_t ≈ 0.97 ± 0.01`, |err| ≈ 0.035).
- **Phase-4 adressiert die drei vom Cross-Family-Review benannten Präzisions-Schwächen:**
  (1) **Wolff-Single-Cluster-Sampler** (`wolff2d.py`, `P_add = 1−e^{−2K}`) schlägt das kritische
  Slowing-Down — `τ_int(Wolff) ≪ τ_int(Metropolis)` (gemessen `×12–16` bei L=32);
  (2) **mehrere iterierte RG-Stufen** (`mcrg_multirg.py`) → `y_t` rückt näher an den Fixpunkt:
  bester Iterationswert `|y_t−1| ≈ 0.006`, tiefste-Iter `≈ 0.020` — **beide** schlagen Phase-3b `0.035`;
  (3) **ungerader (magnetischer) Sektor** → `y_h` gegen das exakte Onsager-Orakel `y_h = 15/8 = 1.875`:
  bester Iterationswert `|y_h − 15/8| ≈ 0.002`, tiefste-Iter `≈ 0.003`. **Ehrlich:** „best" = Minimum
  über Iterationen (proximity-selektiert, optimistisch; NICHT die tiefste Stufe — bei kleinem L kein klarer
  Plateau, alle Iterationen geloggt); Rest-finite-Size-Systematik bleibt, **keine** `L→∞`-FSS, **kein** Frontier-Wert.
- **ROADMAP-Inkr.4 — die RBIM-Nishimori ↔ MCRG/QEC-Brücke (Architektur-Schlussstein).**
  `rbim_nishimori.py` implementiert das **±J random-bond Ising-Modell (RBIM) auf der Nishimori-Linie**
  (`p = 1/(1+e^{2β})`) mit DERSELBEN Maschinerie (Wolff-Cluster aus `wolff2d.py`-Idee, RBIM-generalisiert:
  `P_add = 1−e^{−2β·J_ij·s_i·s_j}` auf befriedigten Bonds, hybridisiert mit gewichteten Metropolis-Sweeps
  + aligned-Start-Ordnungsparameter-Protokoll). Das ist **kein Folklore, sondern ein exaktes Mapping**:
  der 2D-±J-RBIM-**Nishimori-Multikritische-Punkt** = Code-Capacity-**Toric/Surface-Threshold**
  `p_c ≈ 0.1094` (Dennis/Kitaev/Landahl/Preskill, *J. Math. Phys.* 43, 2002; Honecker/Picco/Pujol PRL 87,
  2001: `0.1094(2)`; Merz/Chalker PRB 65, 2002: `0.1093(2)`). **Historische
  Pre-RNG-Fix-Artefakte:** `results/inkr4-rbim-nishimori*.json` dokumentieren kleine L=8/12-Scans,
  darunter `p*=0.145` bzw. `0.120`. Diese Werte bleiben als Lineage erhalten, sind aber seit der
  2026-09-19-Härtung der unabhängigen Disorder-/Thermal-RNG-Streams **kein aktueller p_c-Nachweis**.
  Ein kleiner L=8-CI-Scan mit nur 10 Disorder-Realisierungen verschob sich unter der korrekten
  Seed-Policy auf `p*=0.155`; damit ist die frühere Einzel-Lokalisierung als statistisch
  unterbestimmt erkannt. **Aktueller Claim:** Mapping und RBIM-Implementierung sind durch exakte
  L=4-Orakel, Gauge-Invarianz und FM/PM-Sektorprüfungen gestützt; ein eigener numerischer
  Nishimori-`p_c`-Claim bleibt bis Multi-L-FSS + Bootstrap/Disorder-CI in Issue #43 offen.
  Die gemeinsame Repo-Architektur bleibt durch das **exakte RBIM↔QEC-Mapping** fachlich kohärent,
  wird aber nicht mehr aus dem kleinen `p*`-Scan als „empirisch bestätigt" bezeichnet.
- **Phase-6 schließt die drei dokumentierten Phase-4/5-Lücken:** SNIS mit geschlossenem
  χ²-Orakel (`snis.py`), Surrogate-Beschleunigung als Delayed-Acceptance (`surrogate.py`,
  Christen & Fox 2005) und Checkpoint/Restart mit Lockfile (`checkpoint.py`) — alle in **bounded,
  orakel-validierter** Form (s. Abschnitt Phase-6). **Weiterhin offen:** Defensive Mixture,
  SNIS auf 2D/RBIM-Targets, Kombination DA×Diminishing-Adaptation, MMD-Drift.

## Phase-1-MVP: real implementiert vs. offen

| Komponente | Status |
|---|---|
| A-Kernel: adaptiver Single-Spin-Metropolis (`a_kernel.py`) | **real** (detailed balance, Philox-Seed) |
| Foster-Lyapunov-Drift-Guard, conditional-mean (`drift.py`) | **real** (greift + feuert, getestet) |
| Freeze-Vertrag (Issue #51): adaptives Warm-up mit Containment-Clip -> exakter Freeze `beta := beta_star` -> Fixed-Target-Burn-in -> Produktion; Schaetzer sehen nur den Produktions-Record (`require_frozen`, bit-exakt) | **real** (G7, `tests/test_freeze_contract.py`) |
| C-Kernel: 1D-Ising-Decimation-RG-Map (`rg_map.py`) | **real** (lehrbuchexakt, b=2) |
| Jacobian: Complex-Step + zentrale Differenzen + Exponenten/Hyperbolizität | **real** (CS==FD==analytisch) |
| Analytisches Transfer-Matrix-Orakel (`ising1d.py`) | **real** (machine-precision gegen Brute-Force) |
| Selftest-Gates (`cli.py --selftest`, 49 Gates, JSON-Log) | **real** (49/49 [PASS], exit 0) |
| **SNIS mit χ²-Varianz-Bound (`snis.py`, Phase-6)** | **real** — offene 1D-Ising-Kette: χ² GESCHLOSSEN `[cosh(2K_t−K_p)cosh(K_p)/cosh²(K_t)]^{L−1}−1`; ESS/N trifft `1/(1+χ²)` (\|diff\|<0.005); gemessener Bias trifft den geschlossenen O(1/N)-Koeffizienten `(1+χ²)(tanh K_t−tanh(2K_t−K_p))` (bias·N/c ≈ 0.97 @ N=100); MSE ≤ `4(1+χ²)/N` (Agapiou et al. 2017); ESS-Kollaps-Guard beidseitig. **Offen:** Defensive Mixture, 2D/RBIM-Targets |
| Swendsen-MCRG-Schätzer (skalare stochastische R̂ aus Samples, Spec §6) | **real** — `T̂=⟨S'S⟩_c/⟨S'S'⟩_c` vs `tanh(2K)`. Phase-2: exakt-i.i.d.-Sampler (≤0.54σ, Bias↓ mit 1/√N). **Phase-3a: aus dem korrelierten A-Kernel-MCMC mit autokorrelations-bewussten Fehlerbalken** (s.u.) |
| **Autokorr-bewusste Fehler (`autocorr.py`, Phase-3a)** | **real** — FFT-ρ (Wiener-Khinchin), τ_int + Wolff-g-Windowing, Binning-Cross-Check, Block-Jackknife für das Verhältnis. Validiert gegen AR(1)-Orakel + Γ==Binning-Plateau |
| **Multi-Operator-Swendsen-MATRIX (`ising2d.py` + `mcrg_matrix.py`, Phase-3b)** | **real** — 2D-Ising-Checkerboard-Metropolis (vektorisiert) + Majority-Rule-Blocking b=2; ≥2 gerade Operatoren (NN/NNN/Plaquette); `T = A·B⁻¹` via `np.linalg.solve`; Eigenwerte → `y_t = ln λ_max/ln 2`; Block-Jackknife-Fehler. Gegen Onsager `y_t=1` (**grob**: `y_t≈0.97±0.01`, kritisches Slowing-Down) |
| **Wolff-Single-Cluster-Sampler (`wolff2d.py`, Phase-4)** | **real** — `P_add = 1−e^{−2K}`, vektorisierter BFS-Cluster, rejection-free. Energie gegen exakte L=4-Enumeration (\|err\|<0.008); `τ_int(Wolff) ≪ τ_int(Metropolis)` belegt (×12–16 @ L=32) |
| **Multi-RG-Iteration + ungerader Sektor `y_h` (`mcrg_multirg.py`, Phase-4)** | **real** — iterierte Majority-Stufen (L=32→16→8→4); gerader `y_t` konvergiert (bester \|y_t−1\|≈0.006 vs 3b 0.035); 3-Spin-ungerade Operatoren → `y_h` vs Onsager `15/8` (bester \|y_h−15/8\|≈0.002). **Ehrlich:** Rest-finite-Size, keine L→∞-FSS |
| **RBIM-Nishimori ↔ QEC-Brücke (`rbim_nishimori.py`, Inkr.4)** | **real** — ±J-RBIM auf der Nishimori-Linie (`p=1/(1+e^{2β})`); RBIM-generalisierter Wolff (`P_add=1−e^{−2β·J_ij·s_i·s_j}`) + gewichtete Metropolis-Sweeps + aligned-Start. Verifiziert gegen **exakte L=4-Enumeration** (auch frustriert, E/N + ⟨\|m\|⟩) + **Gauge-Invarianz** + Stationaritäts-Sektor (aligned-Start → korrekter FM/PM-Sektor, G-N5). Lokalisiert `p* = 0.145` (L=8) bzw. `0.120` (L=12, |err|=0.011) vs publiziertem `p_c≈0.1094` (Toric-Threshold) — beide Werte committet/regenerierbar. **Ehrlich: grob/Plausibilität, keine L→∞-FSS** |
| **CLT-Varianz σ²_g (`clt.py`, Phase-5)** | **real** — MCMC-CLT `σ²_g = 2·τ_int·Var(g)` (Γ-Methode) + **unabhängiger OBM-Schätzer** (Flegal-Jones 2010). Gegen geschlossene AR(1)-Form `σ²_g=σ²_ε/(1−φ)²` (φ=0.8, Orakel 25.0 → Γ 25.26 rel.0.010, OBM 24.49 rel.0.020). **Coverage beidseitig:** korrektes σ²_g deckt 95%-CI mit 0.937; iid-Annahme UNTERdeckt mit 0.490 |
| **R̂-Multichain (`rhat.py`, Phase-5)** | **real** — rank-normalized split-R̂ + folded-R̂ + bulk/tail-ESS (Vehtari et al. 2021, R̂<1.01). A-Kernel M=4 → R̂=1.0003 (converged, ESS_bulk≈5149). **Beidseitig:** Mittel-Drift → R̂=1.62 (bulk); Skalen-Drift → R̂=1.27 (folded>bulk) |
| **Run-Manifest (`manifest.py` + CLI `phase5`, Phase-5)** | **real** — JSON mit Seeds/Parametern/Versionen/git-SHA/Plattform; `--from-manifest` reproduziert **byte-identisch** (SHA-256). **Beidseitig:** Round-trip == identischer Hash; geänderter Seed → anderer Hash |
| **Surrogate-DA + Drift-Guard (`surrogate.py`, Phase-6)** | **real** — Delayed-Acceptance-Metropolis (Christen & Fox 2005), Surrogat `β̃=β(1+γ)`: γ=0 **bit-identisch** zum Metropolis-A-Kernel; absichtlich miskalibriertes Surrogat (γ=±0.25/0.3) bleibt exakt vs Transfer-Matrix-Orakel (\|err\|<0.05); 34–42 % weniger Stufe-2-Auswertungen (Accounting-Größe, kein gemessener Speedup im 1D-Toy); Drift-Guard hält (γ=0) und feuert (γ groß) — beidseitig |
| **Checkpoint/Restart + Lockfile (`checkpoint.py`, Phase-6)** | **real** — Philox-State-Serialisierung + gemeinsamer Sweep-/Postprocess-Code-Pfad: Interrupt (auch mehrfach) + Resume ⇒ **byte-identischer** `result_hash` wie der ununterbrochene Lauf; O_EXCL-Lockfile gegen konkurrierende Writer (über Laden+Lauf gehalten); SHA-256-Integritäts-Hash weist korrumpierte Checkpoints LAUT ab (unkeyed — Korruptions-Erkennung, keine krypt. Authentifizierung) |
| **Exakte TV-Mischung + adaptive Kette (`mixing.py`, Phase-7)** | **real** — exakte Übergangsmatrix des A-Kernels (Ring L=6, 64 Zustände): d(t) liegt im Spektral-Sandwich `λ*^t/2 ≤ d(t) ≤ √((1−π_min)/π_min)·λ*^t/2` und fällt mit Rate λ* (Fit <1 %); der **echte** Sampler (4000 Ketten) liegt für ALLE 13 Looks simultan im familienweisen TV-Band des exakten Kerns (Bonferroni, Ratio 0.54), β=1.2 fällt heraus (3.42); ein Ein-Sweep-Paritätstest verwirft L±1 Einzelschritte je Sweep; `phase7` endet fail-closed (Exit 1), wenn Band, Parität, Freeze-Vertrag, stationäres Orakel oder Containment reissen; β=0 als nicht geometrisch ergodisch geflaggt. Adaptive Kette exakt (`μ_{t+1}=μ_t P_{β_t}`); Containment: `18.85 ≤ sup_Θ t_rel ≤ 19.50` Sweeps (rigorose Weyl-Intervallschranke; Eigenwerte je Gitterpunkt a posteriori eingeschlossen, Radius ≤ 1.9·10⁻¹², IEEE-754-Standardmodell), außerhalb divergent — **bewiesen** über die Engpass-Schranke `t_rel(β) ≥ e^{2β}/120` (L=6; Cheeger, LPW 2017 Thm 13.10; `mixing.relaxation_time_divergence_lower_bound`), die exakten Werte halten sie ein (β=6: 5.4·10⁴ ≥ 1356). **Befund:** ohne Freeze friert ein summierbarer Schedule mit kleinem T0 β bei β_∞≠β_target ein (T0=1: β_∞=0.549 statt 0.8, TV-Boden 0.088) — seit #51/#53 geschlossen: mit Freeze TV_end < 1e-10 auch bei T0=1 (G48) |
| MMD-Drift + Defensive Mixture (Spec §8/§5) | **offen** (NICHT erledigt) |

### Phase-3a: korrelierter A-Kernel als Sample-Quelle + autokorr-Fehler

Phase-2 nutzte einen exakten **i.i.d.**-Sampler (sauberer 1/√N-Test). Phase-3a verdrahtet die **echte**
Sample-Quelle — die korrelierte Markov-Kette des adaptiven A-Kernels — und ersetzt die naiven Fehlerbalken
durch **autokorrelations-bewusste** (Wolff Γ-Methode + g-Funktions-Windowing, hep-lat/0306017; Binning als
Cross-Check; Block-Jackknife für das Verhältnis T̂). Alles in numpy (keine neuen Runtime-Deps).

**Wissenschaftlicher Kernpunkt (ehrlich belegt, `results/phase3a-akernel-autocorr.json`):** korrelierte
Samples tragen weniger Information, also ist N_eff = N/(2·τ_int) < N und die **korrekten Fehler sind GRÖSSER
als die naiven i.i.d.-Fehler**. Gemessen (A-Kernel, L=64, N=18 000 nach Burn-in):

| K | T̂ ± σ_korr | tanh(2K) | σ_iid (naiv) | Inflation | τ_int(max) | N_eff |
|---|---|---|---|---|---|---|
| 0.3 | 0.537 ± 0.0096 | 0.537 | 0.0095 | 1.006 | 0.65 | 13 745 |
| 0.5 | 0.768 ± 0.0078 | 0.762 | 0.0076 | 1.026 | 0.90 |  9 951 |
| 0.7 | 0.878 ± 0.0065 | 0.885 | 0.0060 | 1.073 | 1.66 |  5 438 |
| 0.9 | 0.924 ± 0.0054 | 0.947 | 0.0048 | 1.129 | 2.81 |  3 198 |

τ_int wächst mit K (langsameres Mischen näher am T=0-Fixpunkt); Inflation > 1 durchgehend; N_eff < N immer.
**Ehrliche Nuance (kein Über-Claim):** das *Verhältnis* T̂ erbt die τ_int der Rohfelder nicht voll (Zähler/
Nenner-Fluktuationen kürzen sich teilweise), daher ist die Inflation moderat; der Block-Jackknife misst die
korrekte Verhältnis-Inflation direkt. K≤0.7 wird gegen das L→∞-Orakel gegated (finite-L-Bias ≪ Fehler);
**K=0.9 ist ein Autokorrelations-Diagnostik-Punkt** — am Rand von Θ wird die endliche-L-Systematik
vergleichbar mit dem Fehlerbalken (kein sauberer 3σ-Treffer behauptet).

### Phase-3b: 2D-Ising + Multi-Operator-Swendsen-MATRIX

Phase-2/3a war **skalar** (1D-Ising, `T_c=0` → kein nicht-trivialer Exponent, nur die Schätz-Maschinerie
prüfbar). Phase-3b bringt das **2D-Ising-Modell** (echter Fixpunkt bei `T_c ≈ 2.269`) und die volle
**Multi-Operator-Matrix**:

- `ising2d.py` — **vektorisierter** Checkerboard-(Schachbrett-)Metropolis (numpy, kein Python-Spin-Loop) +
  Majority-Rule-Blocking `b=2` (Kadanoff) mit **unbiased, deterministischem** Tie-Break (50/50, getestet).
- `mcrg_matrix.py` — gerade Operatoren `S₁=NN`, `S₂=NNN(Diag)`, `S₃=Plaquette`; connected-correlation-Matrizen
  `A_ab=⟨S′_a S_b⟩_c`, `B_ac=⟨S′_a S′_c⟩_c`; RG-Matrix **`T = A·B⁻¹` via `np.linalg.solve`** (keine explizite
  Inverse); Exponenten `y_i = ln|λ_i|/ln 2`; Block-Jackknife-Fehler über die Matrix-Pipeline.

**Resultat (ehrlich, `results/phase3b-swendsen-matrix.json`, L=16, N_op=2, K=K_c, 3 Seeds):**

| Größe | Wert | Orakel (Onsager, web-verifiziert) |
|---|---|---|
| `y_t` (multi-seed) | **0.965 ± 0.009** | `y_t = 1/ν = 1` |
| |y_t − 1| | ≈ 0.035 | — |
| λ_max | ≈ 1.95 | `b^{y_t} = 2` |
| `T = A·B⁻¹` Residuum `max|T·B−A|` | ≈ 2e-13 | 0 (linear-solve) |
| `cond(B)` | ≈ 87 | gut konditioniert |

**Ehrliche Scope-Grenze (kein Über-Claim):** Single-Spin-Metropolis nahe T_c leidet unter **kritischem
Slowing-Down**; kleines L + 1 RG-Stufe → `y_t` ist nur **grob** (Plausibilität, KEIN Frontier-Wert).
Cluster-Algorithmus (Wolff/Swendsen-Wang) + mehrere RG-Iterationen wären für Präzision nötig — das ist
**Phase-4**. Validiert wird die **MATRIX-MASCHINERIE** (≥2 Operatoren, `A·B⁻¹`, Eigenwert-Exponenten) gegen
das exakte Orakel, nicht ein Hochpräzisions-Wert. `y_h = 15/8` (ungerader Sektor) ist nicht implementiert.

## QEC-Diagnostik-Harness (Inkrement 1 + 2 + 3)

Additiver, eigenständiger Strang (`qec_diagnostics.py`, `qec_fit_diagnostics.py`): die
**eigentliche Fehlerkorrektur-Diagnostik**, die dem MCRG-Teil fehlte — logische Fehlerrate
`p_L` vs. physikalische `p` am exakt orakelbaren Repetition-Code. **Kein Decoder erfunden,
keine neuen Dependencies.** Positionierung + Roadmap: `docs/QEC_DIAGNOSTICS_ROADMAP.md`.

- **Inkr. 1** (`qec_diagnostics.py`): exaktes Binomial-Orakel `p_L(n,p)` + vektorisierte
  Monte-Carlo (Majority-Vote) mit `n_sigma`-Beleg gegen das Orakel; Pseudo-Threshold `p*=1/2`.
- **Inkr. 2** (`qec_fit_diagnostics.py`): die drei Standard-Vergleichskennzahlen der QEC-
  Literatur, jede gegen ein **geschlossenes** Orakel (kein Monte-Carlo, kein Decoder):

| Kennzahl | Methode | Orakel | Real gemessen |
|---|---|---|---|
| Code-Distanz-Exponent | sub-threshold log-log-Steigung `p_L`-vs-`p` | `(d+1)/2` (= `C(d,(d+1)/2)`-Leitterm) | `d∈{3,5,7,9}` → worst `abs_err = 7.2e-4` |
| Pseudo-Threshold | Kurven-Kreuzungs-Bisektion | analytisch `p* = 1/2` (Symmetrie `p_L(d,½)=½`) | worst `abs_err = 2.2e-16` |
| Lambda-Suppression `p_L(d)/p_L(d+2)` | Distanz-Sprung `d→d+2` @ p=0.1 | small-p `~(A_d/A_{d+2})/p` | `Λ ≈ 3.27 / 3.14 / 3.06` (alle > 1) |

Evidenz: `results/qec-fit-diagnostics-rep-code.json`. Jede Kennzahl ist gegen ihr
geschlossenes Orakel geprüft (s. Tabelle). Ein zusätzlicher Cross-Anchor gegen einen
ML-Brute-Force-Decoder ist für Inkr.3 (PyMatching) vorgesehen; der eigene Prototyp wurde
verworfen (verließ für `d=5` den Codespace) — daher wird hier **keine** Brute-Force-
Vergleichszahl behauptet.

- **Inkr. 3** (`surface_decoder.py`): **ECHTES MWPM-Decoding** via **Stim** (Sampling) +
  **PyMatching 2** (Minimum-Weight-Perfect-Matching) — kein Eigen-Decoder, hinter dem
  optional-dependency-Gate `pip install ".[surface]"`. Ohne das Extra SKIPPEN die Tests
  (sie failen nicht hart). Zwei unabhängige Orakel:

| Orakel | Modell | Vergleich | Real gemessen (regenerierbar) |
|---|---|---|---|
| A | Repetition-Code, code-capacity bit-flip, MWPM (= ML auf 1D-Matching-Graph) | exaktes Binomial-Orakel (Inkr.1) | `d∈{3,5,7}` @ p=0.1, 200k shots → worst `n_sigma = 1.46` |
| B | Rotated-Surface-Code, code-capacity pure-X-flip, MWPM-Threshold (Distanz-Kurven-Kreuzung) | publizierter MWPM-Threshold **0.103** (Dennis et al. 2002) | Paare (7,9)/(9,11)/(7,11) → `p_th ∈ [0.096, 0.098]`, best `abs_err = 0.0050` (80k shots/Zelle, zell-eigene Seeds) |

Evidenz: `results/qec-surface-mwpm.json` (`python -m adaptiverg_qec.surface_decoder`).

- **Inkr. 3.1–3.3 Gate-Log** (`qec_evidence.py`, `qec_decoder_ab.py`): Multi-Round-Baseline und
  Manifest-v2-Pfad laufen jetzt mit committetem Gate-Log; dazu ein **gepaarter Decoder-A/B**
  (Standard-MWPM vs. PyMatching-Correlated-MWPM auf IDENTISCHEN Shots; exakter McNemar,
  gepaarter Multinomial-Bootstrap für Δ, Clopper-Pearson je Arm). 10 Gates Q1–Q10 (Q1–Q4, Q6, Q8,
  Q9 mit expliziter Gegenrichtung, Q5 Orakelvergleich, Q7/Q10 Konsistenz): Null-Rausch-Orakel; Unterdrückung unter / Umkehr über der Schwelle mit
  disjunkten 99%-CP-Intervallen; Manifest-Replay bitgleich, anderer Seed ≠; DEM ohne
  Hyperkanten → Correlated bitgleich zur Baseline; Circuit-Level p=0.006, d=5: Correlated
  besser (McNemar p≈4e-13, CI(Δ) < 0; bei d=3 nicht signifikant). Evidenz: `results/qec-multiround-evidence.json`
  (`python -m adaptiverg_qec.qec_evidence`; CI-Job `surface` fährt es fail-closed).
  **Claim ceiling:** bounded simulation; kein Threshold-, FSS- oder Latenz-Claim.

- **Inkr. 3.4 Sweep + Bootstrap-FSS** (`qec_sweep.py`, `qec_fss.py`): vorregistrierter p×d-Plan
  (SHA-256-Fingerprint, fixed shots, zell-eigene Seeds), Wilson/Jeffreys/Clopper-Pearson je Zelle,
  FSS-Fit `p_L = A + Bx + Cx²`, `x=(p−p_th)d^{1/ν}` (Wang/Harrington/Preskill 2003) mit
  parametrischem Zell-Bootstrap plus Systematik (Distanz-Bins und Fenster mit GEPAART
  gebootstrapten Shifts, Case-Resampling). Validiert gegen das geschlossene Repetition-Orakel
  (p_th=1/2, exaktes ν_eff, Coverage über 100 Replikate) und gegen Daten mit bekannter Drift.
  **Konventions-Fix:** Stim-`DEPOLARIZE1(p)` hat X-Marginale 2p/3 und ist NICHT der
  Literaturkanal; neuer Kanal `phenomenological-bitflip` (basis-dualer Flip p + Messflip p).
  Ergebnis d∈{5,7,9,11}, rounds=d, 50k Shots/Zelle: **p_th = 0.0291 ± 0.0003** (95 %-Bootstrap-Perzentilintervall
  [0.02891, 0.02935]: deckt nur Schussrauschen, nicht Modell-, Fenster- oder Distanzwahl; keine signifikante Distanz-Drift) vs. MWPM-Literatur 2.9 %.
  13 Gates F1–F7/S1–S6, Evidenz `results/qec-sweep-fss.json`.
  **Claim ceiling:** FSS-gestützte bounded simulation für genau diesen Kanal; kein L→∞-Beweis.

> **Ehrliche Korrektheits-Grenze (kein Overclaim):** Validiert wird gegen den MWPM-Wert
> 0.103 (Nulltemperatur-RBIM), **NICHT** gegen den optimalen ML/Tensor-Network-Threshold
> 0.1094 (Nishimori-Punkt) — MWPM ist near-optimal, aber sub-optimal; ein Schätzer, der
> 0.109 „erreicht", wäre verdächtig. Endliche Distanzen liefern **keine** `L→∞`-FSS; der
> Kreuzungs-Schätzer liegt systematisch unterhalb (gemessen mit zell-eigenen Seeds:
> (7,9)→0.0980, (9,11)→0.0962, (7,11)→0.0970 — der Distanz-Drift ist bei 80k Shots/Zelle
> nicht aufgelöst; eine frühere Messung mit geteiltem Seed über alle Zellen war
> rangkorreliert und wurde ersetzt). **Multi-Round-Phenomenological-Baseline: Code + Tests
> seit 2026-09-19, Gate-Log in `results/` noch AUSSTEHEND** (daher nicht als validiert
> ausgewiesen; `_main()` persistiert bisher nur den Code-Capacity-Pfad): Stim injiziert explizit Daten-Depolarisierung je Runde plus
> Mess-Flip-Fehler, der DEM wird mit PyMatching-MWPM dekodiert. Bewusst **noch kein 2.9%-Claim**:
> ein apples-to-apples Threshold braucht ein exakt abgeglichenes Literaturmodell + FSS/Sinter-Sweep.
> Der in Inkr.2 verworfene hand-gerollte Spacetime-Matcher bleibt ersetzt; kein Eigen-Decoder.

## Phase-6: SNIS + Surrogate-DA + Checkpoint/Restart-Lockfile

Schließt die drei seit Phase-4/5 dokumentierten Lücken — jede Komponente gegen ein
**unabhängiges, geschlossenes** Orakel (Evidenz: `results/phase6-snis-surrogate-checkpoint.json`,
regenerierbar via `adaptiverg-qec phase6 --json ...`; Gates G39–G45):

1. **SNIS (`snis.py`):** Reweighting `K_p → K_t` auf der offenen 1D-Ising-Kette. Dort ist die
   χ²-Divergenz **exponential-family-exakt**: `1+χ² = [cosh(2K_t−K_p)cosh(K_p)/cosh²(K_t)]^{L−1}`.
   Validiert: ESS/N trifft `1/(1+χ²)`; der gemessene Bias trifft den **geschlossenen führenden
   Koeffizienten** `bias ≈ (1+χ²)(tanh K_t − tanh(2K_t−K_p))/N` (Delta-Methode; gemessen
   `bias·N/c ≈ 0.97` bei N=100 über 6000 Replikate, korrektes Vorzeichen); die MSE respektiert
   den Bound `4(1+χ²)/N` (Agapiou et al. 2017, Thm 2.1); Delta-Methoden-Fehler kalibriert
   (Schätzung/empirische MSE ∈ [0.88, 0.97]). **ESS-Kollaps-Guard beidseitig:** extremes
   Reweighting (χ²≈7·10⁵) wird geflaggt, gesundes nicht.
2. **Surrogate via Delayed Acceptance (`surrogate.py`):** zweistufiger Metropolis (Christen &
   Fox 2005) — Stufe 1 befragt nur das Surrogat `β̃=β(1+γ)`, Stufe 2 korrigiert exakt. Detailed
   balance gegen das EXAKTE π für **jedes** Surrogat: γ=0 ist **bit-identisch** zum
   Metropolis-A-Kernel (gleicher Philox-Stream), miskalibrierte Surrogate (γ=−0.25/+0.3)
   treffen das Transfer-Matrix-Orakel trotzdem. Die Ersparnis-Zähler (34–42 % weniger
   Stufe-2-Auswertungen) sind eine **Accounting-Größe** — sie zählen, wie oft ein *reales*
   teures Target ausgewertet werden müsste; in diesem 1D-Toy wird ΔH ohnehin für jeden
   Proposal exakt berechnet (kein gemessener Speedup). **Surrogate-Drift-Guard** (Spec
   Phase-4) überwacht die Log-Diskrepanz je Stufe-2-Auswertung: hält bei γ=0, feuert bei
   γ=0.4. **Ehrlich:** 1D-Toy — Korrektheits-Maschinerie, kein Speedup-Claim; DA×Adaptation offen.
3. **Checkpoint/Restart + Lockfile (`checkpoint.py`):** vollständige Philox-State-Serialisierung
   (JSON, verlustfrei) + gemeinsamer `advance_chain`/`postprocess_multichain`-Code-Pfad mit
   `manifest.run()`. **Determinismus-Vertrag:** Interrupt (auch mehrfach) + Resume ⇒
   `result_hash` **byte-identisch** zum ununterbrochenen Lauf (Gate G44). Fail-closed:
   O_EXCL-Lockfile gegen konkurrierende Writer/Resumer (über Laden+Lauf gehalten);
   SHA-256-Integritäts-Hash weist korrumpierte/inkonsistent editierte Checkpoints laut ab
   (Gate G45) — **unkeyed**, d. h. Korruptions-Erkennung, *keine* kryptographische
   Authentifizierung gegen Akteure mit Schreibzugriff; atomare Writes (`os.replace`);
   Checkpoints auch an Ketten-Grenzen.

Zusätzlich wurden im selben Inkrement Audit-Befunde gefixt (Details im PR/Commit): zell-eigene
Seeds in den QEC-Sweeps (vorher teilten alle Zellen einer Kurve denselben RNG-Stream),
Jeffreys-regularisierte Standardfehler (Null-Ereignis-Zellen sind jetzt falsifizierbar),
`n_sigma` der Multi-Seed-Validierung auf SEM statt Einzel-Seed-std (√8 strenger), R̂ erkennt
konstante Ketten mit verschiedenen Mitteln als nicht-konvergiert, Manifest-Validierung an der
Vertrauensgrenze, `rg_map`-dtype-Härtung.

## Phase-7: exakte TV-Mischung + adaptive Kette

Schließt die zwei ältesten offenen Akzeptanzkriterien der ROADMAP — Phase 1 „TV-Distanz fällt
(geometrische Ergodizität)" und Phase 2 „Mischzeiten beschränkt (Containment)" — mit **exakten**
Orakeln statt Plots (Evidenz: `results/phase7-mixing-tv.json`, regenerierbar via
`adaptiverg-qec phase7 --json ...`; Gates G46–G49):

1. **Exakter Kern.** Der MVP-Ring hat den endlichen Zustandsraum `{0,1}^L`. Für L=6 wird die
   Übergangsmatrix eines Sweeps (`P = P_1^L`, identisch zu `a_kernel._sweep`) vollständig
   aufgestellt; die Zielverteilung trifft das separat geschriebene `ising1d`-Orakel auf
   ≤ 1e-15 (gemessen max 5.6e-17 über β∈{0.3, 0.8, 1.5, 2.0}; Feld `stationary_oracle` im
   Artefakt, G46 und `phase7` scheitern, wenn es reißt). Reversibilität wird **skalenfrei**
   geprüft — `D^{1/2} P D^{-1/2}` muss bis 1e-12 symmetrisch sein (gemessen ≤ 7e-17), nicht
   nur der absolute Fluss, der bei seltenen Zuständen (π ~ 1e-16) jeden bedingten Fehler
   verschluckt — und ist Vorbedingung, sonst fail-closed.
2. **Spektral-Sandwich (Levin/Peres/Wilmer 2017, Kap. 12).** Die exakte Worst-Case-Distanz
   `d(t)` liegt für β∈{0.3, 0.8, 1.5} zwischen `λ*^t/2` und `√((1−π_min)/π_min)·λ*^t/2`; die
   gefittete Zerfallsrate trifft λ* auf <1 %. **Gegenrichtung:** bei β=0 (jeder Flip akzeptiert,
   L gerade) erhält ein Sweep die Parität — λ*=1, TV bleibt ≥0.49, Guard flaggt „nicht geometrisch ergodisch".
3. **Der echte Sampler trägt diesen Kern.** 4000 unabhängige Ketten durch `advance_chain`: die
   empirische Randverteilung liegt für **alle** t=0..12 **simultan** im Band
   `½Σ√(p(1−p)/n) + √(ln(2K/δ)/(2n))` um `δ_{x0}P^t` (Jensen + McDiarmid je Look,
   Bonferroni über K=13 Looks, Familien-δ=1e-6; vorab fixierte endliche Familie, nicht
   anytime-gültig) — Ratio 0.54 (G47: 0.51); gegen den Kern bei β=1.2 fällt sie heraus
   (3.42 / G47: 3.39). **Schrittzahl je Sweep direkt:** nach EINEM Sweep vom alternierenden
   Start (x0=21, β=0.3) kippt fast jeder angenommene Flip das Paritätsvorzeichen; gegen
   `P_1^L` 0.05, gegen `P_1^{L−1}` 8.63, gegen `P_1^{L+1}` 6.81 (Hoeffding, δ=1e-6).
   **Ehrliche Trennschärfe:** ein um 12 % falsches β erkennt das Band bei n=4000 nicht; die
   Parität sieht nur ungerade Schrittzahl-Abweichungen (L±2: 2.35 / 1.52, schwach).
4. **Adaptive Kette exakt.** Weil der MVP β deterministisch adaptiert, ist die Randverteilung
   `μ_{t+1} = μ_t P_{β_{t+1}}` exakt berechenbar (Schedule bit-identisch zu
   `run_adaptive_mcmc(warmup_steps=W)`, geprüft für W ∈ {0, 1, 30, 79}). **Freeze-Vertrag
   (#51/#53):** ab dem Freeze ist β bit-gleich β_target und die Kette zeithomogen; selbst beim
   schlechtesten Warm-up-Schedule (c=0.5, T0=1, Freeze nach 30 Sweeps) ist TV zu π_target am
   Ende < 1e-10 (G48). **Containment:** `18.85 ≤ sup_{β∈Θ} t_rel ≤ 19.50` Sweeps — untere
   Grenze = Gittermaximum (bei β=2.0), obere = rigorose Weyl-Intervallschranke über das
   GANZE Θ (`mixing.relaxation_time_sup_bound`, h=0.002; G49 nutzt h=0.01 → ≤ 22.69 < 25).
   „Rigoros“ heisst hier: μ_* je Gitterpunkt kommt nicht ungeprüft aus dem Eigenlöser,
   sondern ist a posteriori eingeschlossen (Residuum + Orthogonalitätsdefekt der
   berechneten Eigenvektoren, Polarzerlegung + Weyl; Matrixaufbau mit gegen `Decimal`
   gemessenem `exp`; alle Rundungen nach oben, Standardmodell IEEE-754 binary64). Ein
   ungenauer Löser vergrössert den Radius, statt die Schranke still falsch zu machen;
   beide Grenzen sind so zertifiziert (die untere rechnet mit μ_* minus Radius).
   Ein Gitter allein reicht nicht: t_rel ist auf Θ nicht monoton (für kleine β dominiert der
   Paritäts-Eigenwert nahe −1). Richtung kritischer Punkt (β_c=∞) wächst t_rel ungebremst
   (β=4: 994, β=6: 54 252).
5. **Befund ([LÜCKE], beziffert; seit #51/#53 im Sampler geschlossen).** OHNE Freeze — so lief
   der Sampler bis #53 — friert ein summierbarer Schedule (Σa_t<∞) die Adaption ein: `β_∞ − β_target = (β_0 − β_target)·Π(1−a_t)`. Mit T0=1 endet β bei 0.549 statt 0.8, und
   die Kette konvergiert exakt nach π_{β_∞} — der TV-Abstand zu π_target bleibt bei 0.088.
   Beim Default ist `Π(1−a_t) ≈ e^{−50}` und der Effekt numerisch null; wer T0 verkleinert,
   bekommt einen anderen Zielparameter, ohne dass ein bisheriger Guard anschlägt. G48 hält diese
   Defektklasse (`freeze_at = n`) als Gegenrichtung zum Freeze-Vertrag fest.

**Ehrlich:** exakt nur für 2^L ≤ 4096 Zustände (1D-Ring). Für große L und 2D bleiben
R̂/ESS und τ_int die Diagnostik; Phase 7 kalibriert, dass sie auf einem Kern mit exakt
bekanntem Mischverhalten arbeiten.

## Issue #43: Nishimori-`p_c` mit Multi-L-FSS — Research-Gate (NEU, Inkr.5)

Der frühere Einzel-L-`|m|`-Scan (Inkr.4) war statistisch unterdimensioniert. Der eigene
`p_c`-Claim ruht jetzt auf **zwei methodisch unabhängigen Wegen**, jeweils mit exakten Orakeln,
Bootstrap-CIs und regenerierbarem Evidenz-Pack:

| Weg | Methode | Orakel / Zertifikat | Ergebnis |
|---|---|---|---|
| MC (`rbim_fss.py`) | Zwei-Replika-Checkerboard-**Heat-Bath**, vektorisiert über 1000 Realisierungen/Zelle, L=6–12; Crossings + Collapse von `U4`, `xi/L` | Nishimori-Energie `-2(1-2p)` + `[m^2]=[q^2]` je Zelle (alle \|z\|<2.3; Sampler-/Konventions-Orakel, **kein** Äquilibrierungs-Zertifikat); Bracket hot/aligned bei L=12, 16000 Sweeps: \|z\|≤1.2; Fenster nach 4000 vs. 16000 Sweeps: z=3.5 bei p=0.095 (4000 Sweeps reichen dort nicht) | `xi/L`: **`p_c = 0.1100 [0.1076, 0.1123]`**, `nu = 1.40 [1.08, 1.89]` (neu erzeugt 2026-12-02 mit dem aktuellen Heat-Bath-Kern) |
| exakt (`planar_ml.py`) | ML-Decoder des planaren Surface-Codes = exakte RBIM-Zustandssummen per Transfer-Matrix, d=5–13, gepaart gegen MWPM | log Z == Brute-Force-Coset-Enumeration (\|Δ\|<1e-10); exakte d=3-ML-Rate aus allen 2^13 Fehlern | ML (alle d, führende Ordnung, **nur statistisches CI**): **`p_c = 0.1084 [0.1078, 0.1089]`**, **`nu = 1.55 [1.46, 1.65]`**; Distanz-Bins d≥5/7/9: `0.1084 / 0.1089 / 0.1097` (monoton steigend, s. u.); d=13-Crossings enthalten 0.1092 im CI; MWPM gepaart: `p_c = 0.1028 [0.1023, 0.1034]`, ML besser in 35/35 Zellen (z≥11.8) |

**Fortschreibung 2026-12-23 (NEU) — Korrekturen zum Scaling, d bis 31, äquilibrierter MC-Lauf:**

| Weg | Ergebnis (`p_c`) | was das Intervall abdeckt |
|---|---|---|
| exakter ML-Decoder in Polynomialzeit (`planar_fermion.py`), registrierter Plan d=5–31, 24.75 Mio. gepaarte Samples (`planar_fss.py`, Gates P1–P7) | **ML `0.10929 ± 0.00018`**, `nu = 1.56 ± 0.04` | 1σ aus Schussrauschen ⊕ Streuung über 20 Fit-Modelle (AIC-gewichtet; mit/ohne Korrekturterm `d^-ω`, ω ∈ {0.7, 1, 1.5, 2, 3}) |
| MWPM auf denselben Samples | **`0.10288 ± 0.00011`**, `nu = 1.48 ± 0.04`; ML gepaart besser in 81/81 Zellen (z ≥ 29.6) | wie oben |
| Monte Carlo L=6–12, float64-Kern, vierfacher Burn-in (`results/rbim-nishimori-fss-mc-float64-long.json`) | `xi/L`: `0.1095 [0.1067, 0.1122]`, `nu = 1.51 [1.14, 2.09]` | 95 %-Bootstrap-Perzentil, nur Unordnungsrauschen, führende Ordnung |

- Der ältere ML-Wert `0.1084` war ein Artefakt der führenden Ordnung: auf allen d=5–31 wird
  dieser Fit von den Daten verworfen (P = 0.007). Mit Korrekturterm stimmt `p_c` mit dem
  Literaturwert `0.10919(7)` innerhalb von 0.5 Fehlern überein.
- **Grenzen:** Abdeckung am Arbeitspunkt (nominal 95 %) 0.84–0.99 für ML und 0.85–0.97 für MWPM;
  bei einer langsamen Korrektur (ω = 0.7) ist das Intervall also zu schmal. ω ist weder
  angepasst noch an der Primärquelle geprüft. Kein L→∞-Beweis, Kanal: Bit-Flip mit perfekter
  Syndrommessung.
- **[KORREKTUR]** Der bisherige Burn-in (16000 Sweeps, L=12) reichte bei p=0.095 nicht: das
  hot/aligned-Bracket liegt mit float64-Kern bei z=3.07 und schließt sich erst mit 64000 Sweeps
  (|z| ≤ 1.2 für alle L). `rbim_fss` urteilt darüber jetzt selbst (`equilibration_verdict`).

Die Tabelle darüber ist der Stand vom 2026-12-02. Literaturanker: `p_c = 0.10919(7)`, `nu = 1.53(4)` (Hasenbusch et al., PRE 77, 051115, 2008);
MWPM `≈ 0.103`. **Claim-Tier:** FSS-gestützte Simulation bei kleinem L/d, keine
Korrektur-zum-Scaling-Kontrolle, kein Frontier-Wert. **Adjudikation 2026-12-02
(`qec_fss_bins.py`, `results/qec-fss-distance-bins.json`, Gates B1–B6):** das ML-CI
`[0.1078, 0.1089]` ist ein rein statistisches Intervall des Fits führender Ordnung. Die
Schätzer in Distanz-Bins steigen monoton Richtung Literaturwert (d≥9: `0.1097 [0.1083, 0.1112]`,
enthält `0.10919`); der gepaarte Trend `+0.0013 [−0.00005, +0.0028]` ist bei diesen Zählern
NICHT signifikant, stat ⊕ max. Shift ergibt `0.1084 ± 0.0007`. Der Ausschluss des Literaturwerts
durch das All-d-CI ist deshalb **nicht belastbar** und wird nicht behauptet. **Dokumentiertes Negativ-Resultat:**
Single-Spin-Metropolis zertifiziert für L≥16 kein Gleichgewicht im Budget; der RBIM-Wolff-Cluster
degeneriert am Nishimori-Punkt zum globalen Flip (99.4 % des Gitters). Details:
`docs/ROADMAP.md` (Inkr.5).

## Schnellstart

```bash
pip install -e ".[dev]"
adaptiverg-qec selftest          # 49 Gates, exit 0 gdw alle [PASS]
adaptiverg-qec demo              # A-Kernel + C-Kernel-Demo
adaptiverg-qec phase5 --json results/phase5-clt-rhat-manifest.json --manifest-out results/phase5-manifest.json
adaptiverg-qec phase5 --from-manifest results/phase5-manifest.json   # byte-identische Reproduktion (CLT+R-hat, Phase-5)
adaptiverg-qec phase6 --json results/phase6-snis-surrogate-checkpoint.json  # SNIS+DA+Checkpoint (Phase-6)
adaptiverg-qec phase7 --json results/phase7-mixing-tv.json  # exakte TV-Mischung + adaptive Kette (Phase-7)
pytest                           # Test-Suite
python -m adaptiverg_qec.qec_diagnostics      # results/qec-diagnostics-rep-code.json (Inkr.1)
python -m adaptiverg_qec.qec_fit_diagnostics  # results/qec-fit-diagnostics-rep-code.json (Inkr.2)
pip install ".[surface]"                       # optionales MWPM-Extra (stim + pymatching)
python -m adaptiverg_qec.surface_decoder      # results/qec-surface-mwpm.json (Inkr.3, braucht [surface])
python -m adaptiverg_qec.qec_evidence         # results/qec-multiround-evidence.json (Inkr.3.1-3.3, braucht [surface])
python -m adaptiverg_qec.mcrg_matrix    # schreibt results/phase3b-swendsen-matrix.json
python -m adaptiverg_qec.mcrg_multirg   # schreibt results/phase4-wolff-multirg.json (Wolff+Multi-RG+y_h)
python -m adaptiverg_qec.rbim_fss       # results/rbim-nishimori-fss-mc.json (Issue #43, MC-FSS, ~20 min/3 Kerne)
python -m adaptiverg_qec.planar_ml      # results/planar-ml-threshold.json (Issue #43, exakter ML vs MWPM, [surface])
python -m adaptiverg_qec.planar_fss --workers 3 --json out.json   # registrierter Plan d=5..31, ~95 min/3 Kerne, [surface]
python -m adaptiverg_qec.planar_fss --reanalyse results/planar-fss-d31.json --json out.json   # Gates P1-P7 auf committeten Zählern
python -m adaptiverg_qec.qec_fss_bins   # results/qec-fss-distance-bins.json (Distanz-Bins + Jackknife auf committeten Zaehlern, B1-B6)
```

## Inhalt
- `src/adaptiverg_qec/` — Phase-1-MVP-Code (A-Kernel, C-Kernel, Drift-Guard, Orakel, CLI/Selftests).
- `tests/` — Test-Suite (Orakel-Vergleiche, Reproduzierbarkeit, Negativ-/Edge-Gates).
- `results/` — Gate-Logs (Evidenz, AGENTS.md-Pflicht).
- `spec/AdaptiveRG_QEC_Engine_Spec_v1_0_hardened.pdf` — gehärtete Kernel-Spec v1.0: augmentierter Zustand,
  Foster-Lyapunov-Drift (Meyn & Tweedie), Petite-Set/Minorization, Diminishing-Adaptation + Containment
  (Roberts & Rosenthal 2007), SNIS-Sampling-Bounds, *Unified Stability–RG Convergence Theorem*.
- `spec/AdaptiveRG-QEC_ProofBlock_v1.1_KernelSpec_v1.2.docx` — Beweis-Block: P1 (Ergodizität A-Kern),
  P2 (RG-Fixpunkt-Konsistenz), CLT (Andrieu & Moulines).
- `spec/AdaptiveRG-QEC_ProofBlock_v1.3_corrections.md` — **Errata-Companion v1.3** zum obigen ProofBlock:
  korrigiert 4 mathematisch defekte Knoten (P4.1 `n_eff`-Doppel-Deflation, P3.1 Jacobian-Rate, P3.3
  Eigenwert-Bound `sep⁻¹`→κ(λ), P2.1/P2.2 Kugel-Bedingung→W^s∩B). Numerische Orakel (Defekt 3 & 4) als
  lauffähiger Reproducer `spec/reproducers/proofblock_v13_oracles.py` → `results/proofblock-v13-oracles.json`.
- `docs/ROADMAP.md` — die 5-Phasen-Implementierungs-Roadmap (Phasen 1–5 in bounded MVP-Form
  abgearbeitet; Phase-6-Inkrement schließt die SNIS/Surrogate/Checkpoint-Restlücken; verbleibende
  offene Punkte dort ehrlich gelistet).
- `requirements-lock.txt` — eingefrorene Referenz-Umgebung (Reproduzierbarkeits-Hilfe; die
  Bibliothek selbst pinnt NICHT, s. pyproject.toml).

## Provenance
Provenienz der Spezifikations-Dokumente: `SOURCES.md` (SHA-256 je Spec-Datei). Die dort genannten
Drive-Orte und Drive-IDs verweisen auf die interne Projektablage und sind nicht öffentlich abrufbar.
Vor Projektbeginn (2026-06-02) wurde geprüft, dass in dieser internen Ablage kein bestehender Code zu
QEC/AdaptiveRG lag.

## Zitieren

Die Zitier-Metadaten stehen in [`CITATION.cff`](CITATION.cff); GitHub zeigt daraus in der
Seitenleiste **"Cite this repository"** (APA, BibTeX). Bitte Version bzw. Commit-SHA mit angeben
und Zahlen nur zusammen mit ihrem Gate-Log in `results/` zitieren.

## Lizenz
Apache-2.0. Attribution: Coworker Research / Coworkerz (keine Einzelnamen).
