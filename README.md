# M2026B: Complete Topological Classification of Binary sI/sII Clathrate Hydrate Phase Diagrams

[![SWH](https://archive.softwareheritage.org/badge/swh:1:rel:98c9f8afaac38c10a6c44356ce72e23a47b7c055/)](https://archive.softwareheritage.org/swh:1:rel:98c9f8afaac38c10a6c44356ce72e23a47b7c055;origin=https://github.com/vitroid/M2026B;visit=swh:1:snp:d0b567371be3ef8e0a5a4fff92fdb9893e5bf238)
[![vdwp SWH](https://archive.softwareheritage.org/badge/swh:1:rel:c01085d7ea901e12e45b18b35c730310d9cb90ab/)](https://archive.softwareheritage.org/swh:1:rel:c01085d7ea901e12e45b18b35c730310d9cb90ab;origin=https://github.com/vitroid/vdwp;visit=swh:1:snp:2f8698ccb1af9ee1f022a68a439737e370f79b50)

Companion code and manuscript repository for:

> **Complete Topological Classification of Structural Transitions in Binary Clathrate Hydrate Phase Diagrams**  
> Masakazu Matsumoto (2026)  
> Preprint: [ChemRxiv (`10.26434/chemrxiv.15013681`)](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013681)  
> Permanent Archive (ISO/IEC 18670): [`swh:1:rel:98c9f8afaac38c10a6c44356ce72e23a47b7c055`](https://archive.softwareheritage.org/swh:1:rel:98c9f8afaac38c10a6c44356ce72e23a47b7c055;origin=https://github.com/vitroid/M2026B;visit=swh:1:snp:d0b567371be3ef8e0a5a4fff92fdb9893e5bf238) (`M2026B` `v1.0`) · [`swh:1:rel:c01085d7ea901e12e45b18b35c730310d9cb90ab`](https://archive.softwareheritage.org/swh:1:rel:c01085d7ea901e12e45b18b35c730310d9cb90ab;origin=https://github.com/vitroid/vdwp;visit=swh:1:snp:2f8698ccb1af9ee1f022a68a439737e370f79b50) (`vdwp` `M2026B`)

A self-contained sequel to [`M2026`](https://github.com/vitroid/M2026) ([ChemRxiv](https://doi.org/10.26434/chemrxiv.15013513/v2)), packaged as an **Agent-Native Research Artifact** (see [`AGENTS.md`](AGENTS.md), [`claims.yaml`](claims.yaml), [`EXPLORATION.md`](EXPLORATION.md), and [`tests/test_claims.py`](tests/test_claims.py)) and built on the open-source Python thermodynamics library [`vdwp`](https://github.com/vitroid/vdwp) (reproducible with annotated tag `M2026B` / `v0.3.0`, commit `a949e0a`).

## Scientific Highlights

- **Slope-Monotonicity Theorem & At-Most-One-Eutectic Theorem**: Within ideal-gas van der Waals–Platteeuw (vdWP) theory, strict convexity of the grand potential ($\Phi_{\mathrm{sI}}, \Phi_{\mathrm{sII}}$)—and of $-1/P_H(y_2)$ along isothermal dissociation-pressure curves—enforces a strict slope ordering $s_1^+ < s_1^- < \dots < s_k^+ < s_k^-$ across all transverse structural transitions, forbidding double-eutectic (`EE`) diagrams and classifying binary $\mathrm{sI}/\mathrm{sII}$ transitions ($k \in \{1, 2\}$) into **6 topological families** and **10 exact fine subtypes**:
  - **Peritectic-like (`M2026`)**: `P` (`P0`, `P1`) and `PP` (`PP0`, `PP1`, `P-P+`).
  - **Eutectic-like (`M2026B`)**:
    - **`E0`** (Simple V-eutectic, 0 interior peaks; e.g., $\mathrm{C_3H_8 + C_2H_6}$ at $50\,\mathrm{atm}$): eutectic pinch-off and large hydration-ratio jump $\Delta r \approx 0.070$.
    - **`E1`** (Single-dome eutectic, 1 interior peak; e.g., $\mathrm{CO_2 + C_3H_8}$ at $50\,\mathrm{atm}$, $\mathrm{Xe + C_3H_8}$): single detached floating stability island.
    - **`E2`** (Double-dome M-eutectic, 2 interior peaks; e.g., Maekawa's $\mathrm{Kr + C_2H_6}$ at $7\,\mathrm{atm}$): predicted twin simultaneously detached $\mathrm{sI}$ and $\mathrm{sII}$ islands above both pure-component dissociation temperatures.
    - **`EP`** (Hybrid eutectic–peritectic re-entrant, 2 crossings; e.g., $\mathrm{CH_4 + CF_4}$ at $50\,\mathrm{atm}$): single-phase floating $\mathrm{sII}$ island with continuous low-temperature re-entrance to $\mathrm{sI}$.
- **Comprehensive 13-Guest Verification**: Verified with zero crossing-order or Slope-Monotonicity violations across all 78 unordered non-polar three-shell Kihara pairs (1,872 ideal-gas + 1,872 PR-EOS/VLE conditions + 234 ideal-gas isobaric ridges), with zero peak-bound violations across all 1,229 single-phase PR-EOS conditions and minor VLE-corner kinks in 72 of 643 VLE-bearing conditions.
- **Benchmark vs. Maekawa (2006)**: Pure-component single-point calibration for $\mathrm{Ar}$ and $\mathrm{Kr}$ (no binary mixture fitting) reproduces the topologies and extremum compositions of Maekawa's $\mathrm{Kr + C_2H_6}$ (`E2`), $\mathrm{Ar + C_2H_6}$ (`P`), and $\mathrm{Xe + C_3H_8}$ (`E1`) phase diagrams.

## Repository Layout

- `AGENTS.md` — AI-agent entry point, source-of-truth hierarchy, verification commands, and extension hooks.
- `claims.yaml` — Machine-readable assumptions (`A1`–`A5`), model provenance, quantitative claims (`C1`–`C7`), and explicit non-claims (`NC1`–`NC6`).
- `EXPLORATION.md` — Dead ends, numerical pitfalls, parameter-space thresholds, and adversarial peer-review audit log.
- `CITATION.cff` & `LICENSE` — CFF 1.2.0 citation metadata and dual licensing (MIT for code/metadata, CC-BY-4.0 for manuscripts/figures).
- `tests/test_claims.py` — Automated `unittest` suite verifying `claims.yaml` invariants and code-vs-LaTeX sync across EN/JA manuscripts.
- `guests.py` — 13 non-polar 3-shell Kihara + NIST critical guest parameters (including pure-component 3-shell `Ar` and `Kr` calibrations).
- `verify_taxonomy.py` — Verification of the Slope-Monotonicity Theorem and 6-family / 10-subtype census (ideal gas, single-phase PR-EOS, PR-EOS + VLE, and 234 isobaric ridges).
- `verify_crossing_bound.py` — $N = 10^6$ Monte Carlo analysis of the maximum crossing count $k$ and explicit physical-ratio vdWP realization of `P-P+`.
- `verify_pure_and_sensitivity.py` — Pure-component dissociation benchmarks (Appendix A) and parameter sensitivity / $\mathrm{CO_2}$ water-activity analysis (Appendix B).
- `plot_theorem_diagram.py` — Generates Figure 1 (Slope-Monotonicity Theorem & complete taxonomy diagram).
- `plot_complete_taxonomy.py` — Generates Figure 2 (6-class master comparison across `P, PP | E0, E1, E2, EP`).
- `plot_maekawa_e2.py` — Generates Figure 3 (Maekawa 2006 $\mathrm{Kr + C_2H_6}$ benchmark and 3D twin-floating-island atlas).
- `plot_atlas.py` — Generates Figures 4–6 (3D non-stoichiometric $(z_2, r, T)$ atlases for `E0`, `E1`, `EP`).
- `plot_pressure_transitions.py` — Generates Figure 7 (isobaric/isothermal pressure-sweep topology transitions and `E2` twin-island temperature window).
- `paper/M2026B.tex` & `paper/M2026B.pdf` — English ChemRxiv manuscript (with Appendices A–B).
- `paper/M2026B-ja.tex` & `paper/M2026B-ja.pdf` — Japanese LaTeX companion manuscript (compiled with LuaLaTeX / `ltjsarticle`).

## Usage

Clone [`vdwp`](https://github.com/vitroid/vdwp) as a sibling directory `../vdwp` checked out at tag `M2026B` (`git checkout M2026B`), install dependencies with Poetry (`poetry install`), and run:

```bash
# Run automated claim verification and code-vs-LaTeX sync tests
poetry run python -m unittest discover -s tests -v

# Run full verification and sensitivity scripts
poetry run python verify_taxonomy.py
poetry run python verify_crossing_bound.py
poetry run python verify_pure_and_sensitivity.py
poetry run python plot_theorem_diagram.py
poetry run python plot_complete_taxonomy.py
poetry run python plot_maekawa_e2.py
poetry run python plot_atlas.py
poetry run python plot_pressure_transitions.py
```
