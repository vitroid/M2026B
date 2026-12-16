# AGENTS.md — AI-Agent Entry Point for M2026B

This repository is structured as an **Agent-Native Research Artifact** for:

> **Masakazu Matsumoto**, *Complete Topological Classification of Structural Transitions in Binary Clathrate Hydrate Phase Diagrams* (2026).  
> Preprint: https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013681

## 1. Source-of-Truth Hierarchy

Treat files in the following authority order when inspecting, auditing, or extending this work:

1. **Executable logic & automated assertions**: `guests.py`, `verify_taxonomy.py`, `verify_crossing_bound.py`, `verify_pure_and_sensitivity.py`, `plot_*.py`, `tests/test_claims.py`, and pinned companion library [`vdwp`](https://github.com/vitroid/vdwp) (tag `M2026B`, commit `a949e0a5371cc88492113823cdc55a70552641ff`).
2. **Machine-readable scientific specification**: `claims.yaml` (assumptions `A1`–`A5`, model provenance, quantitative claims `C1`–`C7`, explicit non-claims `NC1`–`NC6`).
3. **Exploration & review record**: `EXPLORATION.md` (dead ends, numerical pitfalls, parameter thresholds, adversarial peer-review audit log).
4. **Human-readable manuscript renderings**: `paper/M2026B.tex` (`paper/M2026B.pdf`, English) and `paper/M2026B-ja.tex` (`paper/M2026B-ja.pdf`, Japanese).

If any discrepancy is detected between a manuscript and the code/`claims.yaml`, **treat it as a bug** and open a `peer-review` Issue or PR.

## 2. Environment & Verification Commands

Clone [`vdwp`](https://github.com/vitroid/vdwp) as a sibling directory `../vdwp` checked out at tag `M2026B` (`git checkout M2026B`), then install dependencies via Poetry (`poetry install`) or run using the sibling `../vdwp` Poetry virtual environment (`PYTHONPATH=. poetry -C ../vdwp run python ...`).

```bash
# 1. Verify all scientific claims, parameter tables, and EN/JA manuscript sync (< 30 s)
poetry run python -m unittest discover -s tests -v

# 2. Run full verification, Monte Carlo crossing-bound, and Appendix A/B scripts
poetry run python verify_taxonomy.py
poetry run python verify_crossing_bound.py
poetry run python verify_pure_and_sensitivity.py

# 3. Reproduce all manuscript figures (Figs. 1–7)
poetry run python plot_theorem_diagram.py
poetry run python plot_complete_taxonomy.py
poetry run python plot_maekawa_e2.py
poetry run python plot_atlas.py
poetry run python plot_pressure_transitions.py
```

## 3. Core Assumptions & Explicit Non-Claims

Read `claims.yaml` (`assumptions` and `non_claims`) before extrapolating or citing:

- **Core assumptions**: Standard rigid-lattice single-occupancy vdWP (`A1`, TIP4P/Ice empty-hydrate gap `0.0811 kJ/mol`), immiscible pure water `a_w = 1` with automatic `Ih/Lw` switching across `T_ice(P)` (`A2`), ideal-gas linear fugacities for exact mathematical proofs (`A3`), three-shell crystallographic Kihara potential over 13 non-polar/sparingly soluble guests (`A4`), and empirical/Monte Carlo physical-ratio restriction `k <= 2` (`A5`).
- **Parameter / data provenance**: `hybrid` — 11 guests use unmodified literature Kihara parameters (Sloan & Koh 2008; Ballard & Sloan 2002; Parrish & Prausnitz 1972); `Ar` (`eps_k = 155.649 K`) and `Kr` (`eps_k = 181.480 K`) use single-point pure-component calibration for 3-shell compatibility with zero binary mixture fitting. Unmodified `CF4` and `C2H4` substantially overestimate pure `P_diss(273.15 K)` under 3-shell integration (Appendix A).
- **Explicit non-claims (do NOT over-extrapolate)**:
  - `NC1`: Strict convexity and peak-count bounds are not proven for nonlinear real-fluid fugacities or VLE mixtures (72/643 VLE cases show minor liquid-side +1 kinks; 0/1,229 single-phase PR-EOS cases do).
  - `NC2`: Simultaneous twin detached floating islands in `Kr + C2H6` are a model prediction, not an experimental observation in Maekawa (2006) (whose 273.5 and 276.5 K data establish the `E2` double-azeotrope topology with `P_min(sII) > P_pure(C2H6)`).
  - `NC3`: `k >= 3` crossings are not algebraically forbidden in arbitrary vdWP parameter space (`k <= 4` unconstrained, `k <= 3` equal small cages).
  - `NC4`–`NC6`: Unmodified `CF4`/`C2H4` absolute temperatures are qualitative; polar/miscible guests, multi-occupancy, sH, and lattice relaxation are out of scope; global isobaric `-T_H(y)` convexity is verified numerically rather than proven as a theorem.

## 4. Open Extension Hooks (For Forking Agents & Researchers)

1. **Three-shell recalibration of `CF4` and `C2H4`**: Fit pure-component `eps_k` for `CF4` (against 4.15 MPa at 273.15 K) and `C2H4` (against 0.550 MPa at 273.15 K) and re-evaluate the quantitative `Q1`/`Q2` temperatures of `CH4 + CF4` (`EP`) against Kunita et al. (2007).
2. **Beyond rigid-lattice vdWP and binary sI/sII**: Test whether guest-induced lattice relaxation (Anderson 2007; Tanaka et al. 2018), multi-occupancy (`vdwp.cage`), or third-structure competition (`sH`, 3 cage types) preserves or breaks the Slope-Monotonicity ordering.
3. **High-temperature `Kr + C2H6` experimental target map**: Compute calibrated Clausius–Clapeyron extrapolations of `P_min(sII) - P_pure(C2H6)` above 276.5 K to pinpoint the optimal `(P, T)` window for observing simultaneous twin floating islands.
4. **Open peer review**: Submit structured verification reports, counterexamples, or critiques using `.github/ISSUE_TEMPLATE/peer-review.yml`.
