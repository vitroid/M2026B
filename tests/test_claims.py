"""Automated verification suite for M2026B scientific claims and manuscript sync.

Run from the repository root (with sibling ``../vdwp`` checked out at tag ``M2026B``):
    poetry run python -m unittest discover -s tests -v
"""

from __future__ import annotations

from dataclasses import replace
import pathlib
import re
import sys
import unittest

import numpy as np
from scipy.optimize import brentq

try:
    import yaml
except ImportError:
    yaml = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vdwp.eos import compute_binary_fluid_curve
from vdwp.equilibrium import (
    HydrateSystem,
    compute_binary_three_phase_ridge,
    extract_binary_isothermal_domains,
    solve_dissociation_pressure,
)
from vdwp.physconst import ATM_TO_PA, R_KJ
from vdwp.reference import delta_mu_beta_water

from guests import (
    ARGON_3SHELL,
    DEFAULT_STRUCTURES,
    GUEST_BY_NAME,
    KRYPTON_3SHELL,
    SK08_NONPOLAR_GUESTS,
)
from verify_taxonomy import build_alpha_grid, classify_envelope

MANUSCRIPT_FILES = [
    REPO_ROOT / "paper" / "M2026B.tex",
    REPO_ROOT / "paper" / "M2026B-ja.tex",
]


class TestM2026BClaims(unittest.TestCase):
    """Verify machine-readable specs, code-vs-LaTeX sync, and quantitative claims C1–C7."""

    def test_00_metadata_and_manuscript_sync(self) -> None:
        """Ensure UTF-8 metadata files parse cleanly and key parameters match EN & JA TeX."""
        for fname in ("claims.yaml", "CITATION.cff", "AGENTS.md", "EXPLORATION.md", "LICENSE"):
            fpath = REPO_ROOT / fname
            self.assertTrue(fpath.exists(), f"Missing required file: {fname}")
            raw = fpath.read_text(encoding="utf-8")
            self.assertTrue(raw.strip(), f"{fname} is empty")
            if yaml is not None and fname.endswith((".yaml", ".cff")):
                parsed = yaml.safe_load(raw)
                self.assertIsInstance(parsed, dict, f"{fname} did not parse as a YAML mapping")

        sI, sII = DEFAULT_STRUCTURES
        dmu_gap = sI.dmu0 - sII.dmu0
        self.assertAlmostEqual(dmu_gap, 0.0811, places=4)
        self.assertAlmostEqual(ARGON_3SHELL.eps_k, 155.649, places=3)
        self.assertAlmostEqual(KRYPTON_3SHELL.eps_k, 181.480, places=3)
        self.assertEqual(len(SK08_NONPOLAR_GUESTS), 13)

        # Verify code-vs-LaTeX synchronization across both English and Japanese manuscripts
        required_patterns = [
            (r"0\.0811", "TIP4P/Ice empty-hydrate gap 0.0811 kJ/mol"),
            (r"155\.649", "Ar 3-shell eps_k = 155.649 K"),
            (r"181\.480", "Kr 3-shell eps_k = 181.480 K"),
            (r"1,872", "Table 1 total ideal/PR-EOS count 1,872"),
            (r"1,229", "Table 1 single-phase PR-EOS count 1,229"),
            (r"643", "Table 1 VLE PR-EOS count 643"),
            (r"234", "Direct isobaric ridge count 234"),
            (r"277\.21", "Kr+C2H6 7 atm T_eut = 277.21 K"),
            (r"277\.50", "Kr+C2H6 7 atm sI peak = 277.50 K"),
            (r"279\.15", "Kr+C2H6 7 atm sII peak = 279.15 K"),
            (r"275\.64", "C3H8+C2H6 50 atm T_eut = 275.64 K"),
            (r"288\.80", "CO2+C3H8 50 atm sII peak = 288.80 K"),
            (r"280\.53", "CH4+CF4 50 atm sII peak = 280.53 K"),
            (r"240\.37", "CH4+CF4 50 atm Q2 = 240.37 K"),
            (r"M2026B", "vdwp release tag M2026B"),
            (r"a949e0a", "vdwp pinned commit a949e0a"),
        ]
        for tex_path in MANUSCRIPT_FILES:
            self.assertTrue(tex_path.exists(), f"Missing manuscript: {tex_path}")
            tex = tex_path.read_text(encoding="utf-8")
            for pattern, desc in required_patterns:
                self.assertRegex(
                    tex,
                    pattern,
                    f"Code-vs-LaTeX drift: {desc} ({pattern}) missing in {tex_path.name}",
                )

    def test_C1_slope_monotonicity_and_isothermal_P_convexity(self) -> None:
        """Claim C1: Strict convexity of Phi_H(x) and -1/P_H(y) (Proposition 1)."""
        ys = np.linspace(0.0, 1.0, 21)

        for nameA, nameB, T in [
            ("C2H6", "Kr", 273.15),
            ("CH4", "C2H6", 273.15),
            ("CH4", "CF4", 235.0),
            ("CO2", "C3H8", 273.15),
        ]:
            gA, gB = GUEST_BY_NAME[nameA], GUEST_BY_NAME[nameB]
            sys0 = HydrateSystem(T, 10.0 * ATM_TO_PA, (gA, gB), DEFAULT_STRUCTURES, n_grid=120)

            # 1) Strict convexity of Phi_H(x) at fixed (T, P = 20 atm)
            P_fix = 20.0 * ATM_TO_PA
            sysP = HydrateSystem(T, P_fix, (gA, gB), DEFAULT_STRUCTURES, n_grid=120)
            f1 = P_fix * (1.0 - ys)
            f2 = P_fix * ys
            phis = {}
            for st in DEFAULT_STRUCTURES:
                val = np.full_like(ys, sysP.dmu_bW[st.name])
                for c, cnt in st.cage_counts.items():
                    c1, c2 = sysP.langmuir[st.name][c]
                    val -= (cnt / st.nw) * R_KJ * T * np.log1p(c1 * f1 + c2 * f2)
                phis[st.name] = val
                second_diff = np.diff(val, 2)
                self.assertTrue(
                    np.all(second_diff > 0.0),
                    f"Phi_{st.name}(x) failed strict convexity for {nameA}+{nameB}",
                )

            _, _, _, _, mono_ok = classify_envelope(ys, phis["sI"], phis["sII"])
            self.assertTrue(mono_ok, f"Slope-Monotonicity failed for {nameA}+{nameB}")

            # 2) Proposition 1: Strict convexity of -1/P_H(y) including linear dV_w * P term
            for st in DEFAULT_STRUCTURES:
                # Restrict to compositions where the structure has a finite low-pressure root
                if st.name == "sI" and "C3H8" in (nameA, nameB):
                    y_sub = ys[:-2]
                elif st.name == "sII" and "CF4" in (nameA, nameB):
                    y_sub = ys[:-4]
                else:
                    y_sub = ys
                inv_neg_p = []
                for y in y_sub:
                    def res(P_val: float) -> float:
                        v = delta_mu_beta_water(T, P_val, st)
                        for c, cnt in st.cage_counts.items():
                            c1, c2 = sys0.langmuir[st.name][c]
                            v -= (cnt / st.nw) * R_KJ * T * np.log1p(
                                P_val * ((1.0 - float(y)) * c1 + float(y) * c2)
                            )
                        return v

                    p_root = None
                    for p_hi in (2.0e6, 1.0e7, 5.0e7, 2.0e8):
                        if res(p_hi) < 0.0:
                            p_root = brentq(res, 1.0e2, p_hi, xtol=1.0, rtol=1e-10)
                            break
                    self.assertIsNotNone(p_root, f"Could not bracket P_{st.name}({y}) for {nameA}+{nameB}")
                    inv_neg_p.append(-1.0 / float(p_root))
                d2 = np.diff(np.array(inv_neg_p), 2)
                self.assertTrue(
                    np.all(d2 > 0.0),
                    f"-1/P_{st.name}(y) failed Proposition 1 strict convexity for {nameA}+{nameB}: min d2={d2.min()}",
                )

    def test_C2_vle_separation_and_rare_subtypes(self) -> None:
        """Claim C2: Single-phase EP2, VLE-corner +1 kinks (P2/PP2/E3), and explicit P-P+."""
        s0, s1 = DEFAULT_STRUCTURES

        def eval_pr_eos_case(nameA: str, nameB: str, T: float, P_atm: float):
            gA, gB = GUEST_BY_NAME[nameA], GUEST_BY_NAME[nameB]
            Pa = P_atm * ATM_TO_PA
            sysP = HydrateSystem(T, Pa, (gA, gB), DEFAULT_STRUCTURES, n_grid=160)
            fc = compute_binary_fluid_curve(T, Pa, [gA, gB], use_eos=True, n_pts=220)
            theta = np.arctan2(fc.f2, fc.f1)
            order = np.argsort(theta)
            th_s, fA_s, fB_s = theta[order], fc.f1[order], fc.f2[order]
            keep = np.concatenate([[True], np.diff(th_s) > 1e-8])
            al_e = th_s[keep] / (0.5 * np.pi)
            fA, fB = fA_s[keep], fB_s[keep]

            d0 = np.full_like(al_e, sysP.dmu_bW[s0.name])
            for c, cnt in s0.cage_counts.items():
                c1, c2 = sysP.langmuir[s0.name][c]
                d0 -= (cnt / s0.nw) * R_KJ * T * np.log1p(c1 * fA + c2 * fB)
            d1 = np.full_like(al_e, sysP.dmu_bW[s1.name])
            for c, cnt in s1.cage_counts.items():
                c1, c2 = sysP.langmuir[s1.name][c]
                d1 -= (cnt / s1.nw) * R_KJ * T * np.log1p(c1 * fA + c2 * fB)
            return fc.has_vle, classify_envelope(al_e, d0, d1)

        # Single-phase PR-EOS EP2
        has_vle, (coarse, fine, nc, npk, mono) = eval_pr_eos_case("CH4", "C2H6", 273.15, 100.0)
        self.assertFalse(has_vle)
        self.assertEqual(fine, "EP2")
        self.assertTrue(mono)

        # VLE-induced extra-peak cases (P2, PP2, E3) all require has_vle=True while preserving mono_ok
        for gA, gB, T, P_atm, expected_fine in [
            ("Ar", "C2H6", 233.15, 10.0, "P2"),
            ("CH4", "C2H6", 233.15, 10.0, "PP2"),
            ("Kr", "C2H6", 233.15, 10.0, "E3"),
        ]:
            has_vle, (coarse, fine, nc, npk, mono) = eval_pr_eos_case(gA, gB, T, P_atm)
            self.assertTrue(has_vle, f"{gA}+{gB}({T}K,{P_atm}atm) expected VLE")
            self.assertEqual(fine, expected_fine)
            self.assertTrue(mono, f"Slope-Monotonicity failed for VLE case {gA}+{gB}")

        # Explicit physical-ratio (X_16 >= X_14) vdWP realization of P-P+
        x = np.linspace(0.0, 1.0, 1001)
        xs = (3.10, 25.83)
        xl1 = (71.70, 49.40)
        xl2 = (794.99, 49.40)
        gap = 0.036
        d0 = gap - (
            (2.0 / 46.0) * np.log1p(xs[0] * (1.0 - x) + xs[1] * x)
            + (6.0 / 46.0) * np.log1p(xl1[0] * (1.0 - x) + xl1[1] * x)
        )
        d1 = -(
            (16.0 / 136.0) * np.log1p(xs[0] * (1.0 - x) + xs[1] * x)
            + (8.0 / 136.0) * np.log1p(xl2[0] * (1.0 - x) + xl2[1] * x)
        )
        coarse, fine, nc, npk, mono = classify_envelope(x, d0, d1, tol_peak=1e-3)
        self.assertEqual((coarse, fine, nc, npk, mono), ("PP", "P-P+(1)", 2, 1, True))

    def test_C3_isobaric_ridge_consistency(self) -> None:
        """Claim C3: Endothermic dPhi_H/dT > 0 and Slope-Monotonicity on representative isobaric ridges."""
        g1, g2 = GUEST_BY_NAME["C2H6"], GUEST_BY_NAME["Kr"]
        Pa = 7.0 * ATM_TO_PA
        sys_lo = HydrateSystem(276.0, Pa, (g1, g2), DEFAULT_STRUCTURES, n_grid=120)
        sys_hi = HydrateSystem(277.0, Pa, (g1, g2), DEFAULT_STRUCTURES, n_grid=120)
        for st in DEFAULT_STRUCTURES:
            phi_lo = float(sys_lo.phi_w(st.name, [0.5 * Pa, 0.5 * Pa]))
            phi_hi = float(sys_hi.phi_w(st.name, [0.5 * Pa, 0.5 * Pa]))
            self.assertGreater(phi_hi, phi_lo, f"dPhi_{st.name}/dT must be > 0 (endothermic)")

        # Check representative ideal-gas isobaric ridges satisfy Slope-Monotonicity
        for pair, P_atm in [(("C2H6", "Kr"), 7.0), (("C3H8", "C2H6"), 50.0), (("CO2", "C3H8"), 50.0)]:
            gA, gB = GUEST_BY_NAME[pair[0]], GUEST_BY_NAME[pair[1]]
            ridges, _ = compute_binary_three_phase_ridge(
                P_atm * ATM_TO_PA, (gA, gB), DEFAULT_STRUCTURES,
                use_eos=False, n_y=15, T_min=180.0, T_max=320.0, n_grid=60,
            )
            ys = np.array([p.y2_gas for p in ridges["sI"]])
            t0 = np.array([p.T_diss for p in ridges["sI"]])
            t1 = np.array([p.T_diss for p in ridges["sII"]])
            t0c = np.where(np.isfinite(t0), t0, 100.0)
            t1c = np.where(np.isfinite(t1), t1, 100.0)
            coarse, _, _, _, mono = classify_envelope(
                ys, -t0c, -t1c, tol_diff=1e-4, tol_slope=1e-4, tol_peak=0.01
            )
            self.assertNotEqual(coarse, "EXOTIC")
            self.assertTrue(mono)

    def test_C4_physical_cage_ratios(self) -> None:
        """Claim C4: Physical 13-guest cage ratios at 273.15 K (C_16/C_14 >= 1.04, C_12 ratio in [0.76, 1.00])."""
        sys0 = HydrateSystem(273.15, 10.0 * ATM_TO_PA, SK08_NONPOLAR_GUESTS, DEFAULT_STRUCTURES, n_grid=160)
        c12_1 = np.array(sys0.langmuir["sI"][12])
        c14_1 = np.array(sys0.langmuir["sI"][14])
        c12_2 = np.array(sys0.langmuir["sII"][12])
        c16_2 = np.array(sys0.langmuir["sII"][16])

        for i, g in enumerate(SK08_NONPOLAR_GUESTS):
            if c12_1[i] > 1e-20:
                r12 = c12_2[i] / c12_1[i]
                self.assertGreaterEqual(r12, 0.76, f"Unexpected C12 ratio for {g.name}: {r12}")
                self.assertLessEqual(r12, 1.01, f"Unexpected C12 ratio for {g.name}: {r12}")
            if c14_1[i] > 1e-20:
                r_lg = c16_2[i] / c14_1[i]
                self.assertGreaterEqual(r_lg, 1.03, f"Unexpected C16/C14 ratio for {g.name}: {r_lg}")

    def test_C5_maekawa_e2_and_twin_islands(self) -> None:
        """Claim C5: Maekawa Kr + C2H6 (7 atm) E2 ridge invariants and detached twin islands at 277.38 K."""
        gC2, gKr = GUEST_BY_NAME["C2H6"], GUEST_BY_NAME["Kr"]
        P_Pa = 7.0 * ATM_TO_PA
        ridges, quads = compute_binary_three_phase_ridge(
            P_Pa, (gC2, gKr), DEFAULT_STRUCTURES,
            use_eos=True, n_y=25, T_min=240.0, T_max=290.0, n_grid=100,
        )
        self.assertEqual(len(quads), 1)
        q = quads[0]
        self.assertAlmostEqual(q.y2_gas, 0.328, delta=0.005)
        self.assertAlmostEqual(q.T, 277.21, delta=0.05)

        t1 = np.array([p.T_diss for p in ridges["sI"]])
        t2 = np.array([p.T_diss for p in ridges["sII"]])
        y = np.array([p.y2_gas for p in ridges["sI"]])
        t_pk_sI = float(np.nanmax(t1[y < q.y2_gas]))
        t_pk_sII = float(np.nanmax(t2[y > q.y2_gas]))
        self.assertAlmostEqual(t_pk_sI, 277.50, delta=0.05)
        self.assertAlmostEqual(t_pk_sII, 279.15, delta=0.05)
        self.assertAlmostEqual(t_pk_sI - q.T, 0.29, delta=0.03)

        # Verify simultaneous twin detached islands at T = 277.38 K
        dom = extract_binary_isothermal_domains(
            277.38, P_Pa, (gC2, gKr), DEFAULT_STRUCTURES,
            use_eos=True, n_theta=120, n_grid=100,
        )
        self.assertEqual(len(dom.loops_r["sI"]), 1)
        self.assertEqual(len(dom.loops_r["sII"]), 1)
        self.assertEqual(len(dom.coexistence_bands), 0)

        def z_range(loop: np.ndarray) -> tuple[float, float]:
            rtot = loop[:, 0] + loop[:, 1]
            z = loop[:, 1] / rtot
            return float(z.min()), float(z.max())

        z1_lo, z1_hi = z_range(dom.loops_r["sI"][0])
        z2_lo, z2_hi = z_range(dom.loops_r["sII"][0])
        self.assertGreater(z1_lo, 0.05)  # detached from pure C2H6 axis
        self.assertLess(z1_hi, z2_lo)    # separated by hydrate-free gap
        self.assertLess(z2_hi, 0.95)     # detached from pure Kr axis

    def test_C6_e0_e1_ep_and_co2_aw(self) -> None:
        """Claim C6: E0 eutectic, E1 CO2+C3H8 a_w invariance, and EP CH4+CF4 zero-VLE."""
        from vdwp.eos import pr_eos_mixture
        from vdwp.equilibrium import solve_dissociation_temperature

        P50 = 50.0 * ATM_TO_PA
        sI, sII = DEFAULT_STRUCTURES

        # E0: C3H8 + C2H6 at 50 atm -> verify eutectic point Q1(0.326, 275.64 K) and large dr ~ +0.070
        gC3, gC2 = GUEST_BY_NAME["C3H8"], GUEST_BY_NAME["C2H6"]
        dom_e0 = extract_binary_isothermal_domains(
            273.50, P50, (gC3, gC2), DEFAULT_STRUCTURES, use_eos=True, n_theta=120, n_grid=100
        )
        self.assertGreaterEqual(len(dom_e0.coexistence_bands), 1)
        self.assertGreaterEqual(len(dom_e0.tielines_r), 1)
        pA, pB = dom_e0.tielines_r[0]
        r_sI = float(pA[0] + pA[1])
        r_sII = float(pB[0] + pB[1])
        self.assertAlmostEqual(r_sI - r_sII, 0.070, delta=0.008)

        # Verify eutectic T_eut = 275.64 K at y_C2H6 = 0.326
        sys_q = HydrateSystem(275.64, P50, (gC3, gC2), DEFAULT_STRUCTURES, n_grid=120)
        fc_q = compute_binary_fluid_curve(275.64, P50, [gC3, gC2], use_eos=True, n_pts=160)
        f1_q, f2_q = pr_eos_mixture(275.64, P50, [1.0 - 0.326, 0.326], [gC3, gC2])[0]
        self.assertAlmostEqual(float(sys_q.phi_w("sI", [f1_q, f2_q])), 0.0, delta=0.03)
        self.assertAlmostEqual(float(sys_q.phi_w("sII", [f1_q, f2_q])), 0.0, delta=0.03)
        # Just above T_eut (276.50 K): pinched-off corridor (no coexistence band, 2 separate islands)
        dom_e0_hi = extract_binary_isothermal_domains(
            276.50, P50, (gC3, gC2), DEFAULT_STRUCTURES, use_eos=True, n_theta=120, n_grid=100
        )
        self.assertEqual(len(dom_e0_hi.coexistence_bands), 0)
        self.assertEqual(len(dom_e0_hi.loops_r["sI"]), 1)
        self.assertEqual(len(dom_e0_hi.loops_r["sII"]), 1)

        # E1: CO2 + C3H8 at 50 atm (a_w = 1.00 vs 0.98) -> verify pure CO2 and sII dome height ~ +3.95 K
        gCO2 = GUEST_BY_NAME["CO2"]
        for aw, expected_pure_co2 in [(1.00, 284.86), (0.98, 283.18)]:
            t_co2 = solve_dissociation_temperature(
                P50, gCO2, sI, use_eos=True, T_min=265.0, T_max=295.0, n_grid=120, water_activity=aw
            )
            self.assertAlmostEqual(t_co2, expected_pure_co2, delta=0.10)

            def res_pk(T_val: float) -> float:
                sysT = HydrateSystem(T_val, P50, (gCO2, gC3), (sII,), n_grid=100, water_activity=aw)
                fcT = compute_binary_fluid_curve(T_val, P50, [gCO2, gC3], use_eos=True, n_pts=80)
                return float(np.min(sysT.phi_w("sII", [fcT.f1, fcT.f2])))

            t_pk = float(brentq(res_pk, 280.0, 293.0, xtol=1e-3))
            self.assertAlmostEqual(t_pk - t_co2, 3.95, delta=0.12)

        # EP: CH4 + CF4 at 50 atm -> zero VLE across 210–285 K, floating sII at 280.15 K
        gCH4, gCF4 = GUEST_BY_NAME["CH4"], GUEST_BY_NAME["CF4"]
        for Tv in (210.0, 235.0, 260.0, 285.0):
            fc = compute_binary_fluid_curve(Tv, P50, [gCH4, gCF4], use_eos=True, n_pts=100)
            self.assertFalse(fc.has_vle, f"Unexpected VLE in CH4+CF4 at 50 atm, {Tv} K")
        dom_ep = extract_binary_isothermal_domains(
            280.15, P50, (gCH4, gCF4), DEFAULT_STRUCTURES, use_eos=True, n_theta=120, n_grid=100
        )
        self.assertEqual(len(dom_ep.loops_r["sI"]), 0)
        self.assertEqual(len(dom_ep.loops_r["sII"]), 1)

    def test_C7_pure_structures_and_sensitivity(self) -> None:
        """Claim C7: All 12 pure hydrate formers match experimental crystal structure; E2->E1 gap boundary."""
        expected_struct = {
            "Ar": "sII", "O2": "sII", "N2": "sII", "Kr": "sII",
            "CH4": "sI", "Xe": "sI", "C2H4": "sI", "CO2": "sI",
            "CF4": "sI", "C2H6": "sI", "C3H8": "sII", "iC4H10": "sII",
        }
        sI, sII = DEFAULT_STRUCTURES
        for name, exp_st in expected_struct.items():
            g = GUEST_BY_NAME[name]
            p1, p2 = np.inf, np.inf
            for p_hi in (3e6, 3e7, 2e8):
                if not np.isfinite(p1):
                    try:
                        p1 = solve_dissociation_pressure(273.15, g, sI, use_eos=True, P_min=1e3, P_max=p_hi, n_grid=100)
                    except ValueError:
                        pass
                if not np.isfinite(p2):
                    try:
                        p2 = solve_dissociation_pressure(273.15, g, sII, use_eos=True, P_min=1e3, P_max=p_hi, n_grid=100)
                    except ValueError:
                        pass
            mod_st = "sI" if p1 <= p2 else "sII"
            self.assertEqual(mod_st, exp_st, f"Pure structure mismatch for {name}: got {mod_st}, expected {exp_st}")
            if name == "Kr":
                self.assertAlmostEqual(p2 / 1e6, 1.450, delta=0.01)

        # Sensitivity check: C2H6+Kr (7 atm) has twin detached islands at T=277.20 K when gap=0.04,
        # whereas at gap=0.16 the sI peak is submerged beneath sII (E1, no detached sI island).
        gC2, gKr = GUEST_BY_NAME["C2H6"], GUEST_BY_NAME["Kr"]
        P7 = 7.0 * ATM_TO_PA
        sII_004 = replace(sII, dmu0=sI.dmu0 - 0.04)
        dom_004 = extract_binary_isothermal_domains(
            277.20, P7, (gC2, gKr), (sI, sII_004), use_eos=True, n_theta=120, n_grid=100
        )
        self.assertEqual(len(dom_004.loops_r["sI"]), 1)
        self.assertEqual(len(dom_004.loops_r["sII"]), 1)
        self.assertEqual(len(dom_004.coexistence_bands), 0)

        sII_016 = replace(sII, dmu0=sI.dmu0 - 0.16)
        dom_016 = extract_binary_isothermal_domains(
            277.52, P7, (gC2, gKr), (sI, sII_016), use_eos=True, n_theta=120, n_grid=100
        )
        self.assertEqual(len(dom_016.loops_r["sI"]), 0)
        self.assertEqual(len(dom_016.loops_r["sII"]), 1)


if __name__ == "__main__":
    unittest.main()
