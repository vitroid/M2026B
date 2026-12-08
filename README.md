# M2026B: Complete Topological Classification of Binary sI/sII Clathrate Hydrate Phase Diagrams

Companion code and manuscript repository for:

> **Complete Topological Classification of Structural Transitions in Binary Clathrate Hydrate Phase Diagrams: Eutectic Pinch-Off, Floating Stability Islands, and Re-Entrant Coexistence**  
> Masakazu Matsumoto (2026)

A self-contained sequel to [`M2026`](https://github.com/vitroid/M2026) ([ChemRxiv](https://chemrxiv.org/doc/2c978728-ede3-4117-8b7b-ac4b50a60ba8)), built on the open-source Python thermodynamics library [`vdwp`](https://github.com/vitroid/vdwp).

## Scientific Highlights

- **Slope-Monotonicity Theorem & At-Most-One-Eutectic Theorem**: Strict convexity of the van der Waals–Platteeuw grand potentials ($\Phi_{\mathrm{sI}}, \Phi_{\mathrm{sII}}$) enforces a strict slope ordering $s_1^+ < s_1^- < \dots < s_k^+ < s_k^-$ across all transverse structural transitions, forbidding double-eutectic (`EE`) diagrams and classifying all physical binary $\mathrm{sI}/\mathrm{sII}$ transitions ($k \in \{1, 2\}$) into **6 topological families** and **10 exact fine subtypes**:
  - **Peritectic-like (`M2026`)**: `P` (`P0`, `P1`) and `PP` (`PP0`, `PP1`, `P-P+`).
  - **Eutectic-like (`M2026B`)**:
    - **`E0`** (Simple V-eutectic, 0 interior peaks; e.g., $\mathrm{C_3H_8 + C_2H_6}$ at $50\,\mathrm{atm}$): eutectic pinch-off and large hydration-ratio jump $\Delta r \approx 0.070$.
    - **`E1`** (Single-dome eutectic, 1 interior peak; e.g., $\mathrm{CO_2 + C_3H_8}$ at $50\,\mathrm{atm}$, $\mathrm{Xe + C_3H_8}$): single detached floating stability island.
    - **`E2`** (Double-dome M-eutectic, 2 interior peaks; e.g., Maekawa's $\mathrm{Kr + C_2H_6}$ at $7\,\mathrm{atm}$): two simultaneously floating $\mathrm{sI}$ and $\mathrm{sII}$ islands above both pure-component dissociation temperatures.
    - **`EP`** (Hybrid eutectic–peritectic re-entrant, 2 crossings; e.g., $\mathrm{CH_4 + CF_4}$ at $50\,\mathrm{atm}$): supercritical floating $\mathrm{sII}$ island with continuous low-temperature re-entrance to $\mathrm{sI}$.
- **Exhaustive Verification**: Verified with zero violations across 3,744 non-polar 3-shell Kihara conditions (1,872 ideal-gas + 1,872 PR-EOS with convex-hull VLE).
- **Zero-Binary-Fitting Benchmark of Maekawa (2006)**: Pure-component 3-shell noble-gas calibration reproduces Maekawa's experimental $\mathrm{Kr + C_2H_6}$ (`E2`), $\mathrm{Ar + C_2H_6}$ (`P`), and $\mathrm{Xe + C_3H_8}$ (`E1`) phase diagrams without any binary fitting parameters.

## Repository Layout

- `guests.py` — 13 non-polar 3-shell Kihara + NIST critical guest parameters (including pure-component 3-shell `Ar` and `Kr` calibrations).
- `verify_taxonomy.py` — Exhaustive verification of the Slope-Monotonicity Theorem and 6-family / 10-subtype census (ideal gas vs. PR-EOS + VLE).
- `plot_theorem_diagram.py` — Generates Figure 1 (Slope-Monotonicity Theorem & complete taxonomy diagram).
- `plot_complete_taxonomy.py` — Generates Figure 2 (6-class master comparison across `P, PP | E0, E1, E2, EP`).
- `plot_maekawa_e2.py` — Generates Figure 3 (Maekawa 2006 $\mathrm{Kr + C_2H_6}$ benchmark and 3D twin-floating-island atlas).
- `plot_atlas.py` — Generates Figures 4–6 (3D non-stoichiometric $(z_2, r, T)$ atlases for `E0`, `E1`, `EP`).
- `plot_pressure_transitions.py` — Generates Figure 7 (isobaric pressure-sweep topology transitions and `E2` twin-island temperature window).
- `paper/M2026B.tex` & `paper/M2026B.pdf` — English ChemRxiv manuscript.
- `paper/M2026B-ja.tex` & `paper/M2026B-ja.pdf` — Japanese LaTeX companion manuscript (compiled with LuaLaTeX / `ltjsarticle`).

## Usage

Assuming [`vdwp`](https://github.com/vitroid/vdwp) is installed in your Python environment (e.g., via sibling repo `../M2026` Poetry environment):

```bash
python verify_taxonomy.py
python plot_theorem_diagram.py
python plot_complete_taxonomy.py
python plot_maekawa_e2.py
python plot_atlas.py
python plot_pressure_transitions.py
```
