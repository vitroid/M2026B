# NM2027B: Three-Dimensional Phase Diagrams Across the Seven Binary Clathrate Hydrate Mixing Categories

Follow-up study uniting:
1. **Naito's 7-category binary mixing classification** (*Thermodynamic Stabilization of Mixed Gas Hydrates: Systematic Classification of Binary Mixing Behavior and Limits of Multicomponent Mixing*, 7 sign patterns of $D(\alpha) - D(0)$ for $D(\alpha) = \min\{G_{\mathrm{sI}}(\alpha), G_{\mathrm{sII}}(\alpha)\}$ across 36 guest species), and
2. **M2026's grand-potential 3D phase-diagram framework** ([`M2026`](https://github.com/vitroid/M2026), built on [`vdwp`](https://github.com/vitroid/vdwp)).

## Research Focus

While `M2026` analyzed peritectic-like structural transitions (Categories 2 and 3 in Naito's classification, exemplified by $\mathrm{CH_4} + \mathrm{C_2H_6}$ and $\mathrm{CH_4} + \mathrm{C_3H_8}$), this project systematically investigates the **remaining four categories (Categories 4, 5, 6, and 7)**, in which the $\mathrm{sI}/\mathrm{sII}$ intersection produces a **eutectic-like local minimum in $T_{\mathrm{diss}}(y_2)$**:

- **Category 4 (`+ -`)**: True eutectic-like 4-phase point ($L_w + \mathrm{sI} + \mathrm{sII} + F$), hydrate-free $L_w + F$ corridor above $T_{\mathrm{eut}}$, and large $\Delta r = r^{\mathrm{sI}} - r^{\mathrm{sII}}$ loading-driven transitions (e.g., $\mathrm{C_2H_6} + \mathrm{C_3H_8}$, $\mathrm{CO_2} + \mathrm{C_3H_8}$).
- **Category 5 (`+ - +`)**: Isolated mid-composition **floating $\mathrm{sII}$ stability island** above $T_{\mathrm{diss}}(A)$ and composition-induced melting/re-solidification ($\mathrm{sI} \to L_w + F \to \mathrm{sII} \to L_w + F$) (e.g., $\mathrm{C_2H_6}/\mathrm{CO_2} + \mathrm{N_2}/\mathrm{Ar}$).
- **Category 6 (`- + -`)**: Double-peaked $T_{\mathrm{diss}}(y_2)$ with a deep central eutectic valley causing isothermal composition-driven melting and re-solidification into the other crystal structure.
- **Category 7 (`- + - +`)**: **Double floating islands** (detached $\mathrm{sI}$ and $\mathrm{sII}$ stability islands simultaneously suspended in composition space above both pure-component dissociation temperatures, merging via a eutectic $\mathrm{sI}+\mathrm{sII}$ bridge upon cooling).

## Setup

Assuming [`vdwp`](https://github.com/vitroid/vdwp) is cloned as a sibling directory (`../vdwp`):

```bash
poetry install
```
