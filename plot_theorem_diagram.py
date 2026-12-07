#!/usr/bin/env python3
"""Generate Figure 1: Visual proof of the Slope-Monotonicity Theorem and the
complete 6-family (10-fine) classification of binary sI/sII phase diagrams."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9.5})
    fig = plt.figure(figsize=(15.0, 9.0))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.30)

    # -----------------------------------------------------------------------
    # Top Left (cols 0-2): Visual proof of s1+ < s1- < s2+ < s2-
    # -----------------------------------------------------------------------
    ax_p = fig.add_subplot(gs[0, 0:3])
    x = np.linspace(0.0, 1.0, 400)
    # Two clean strictly convex functions crossing twice at alpha_1 ~ 0.25 and alpha_2 ~ 0.85
    g1 = 1.65 * (x - 0.14) ** 2 - 0.42
    g2 = 7.50 * (x - 0.52) ** 2 - 0.72
    diff = g1 - g2
    ic = np.where(diff[:-1] * diff[1:] < 0)[0]
    a1, a2 = float(x[ic[0]]), float(x[ic[1]])
    y1, y2 = float(g1[ic[0]]), float(g1[ic[1]])
    dg1 = lambda t: 3.30 * (t - 0.14)
    dg2 = lambda t: 15.00 * (t - 0.52)

    ax_p.plot(x, g1, color="tab:blue", ls="--", lw=1.2, alpha=0.55)
    ax_p.plot(x, g2, color="tab:orange", ls="--", lw=1.2, alpha=0.55)
    ax_p.plot(np.where(g1 <= g2, x, np.nan), np.where(g1 <= g2, g1, np.nan), color="tab:blue", lw=2.8, label=r"$\Phi_{\mathrm{sI}}(\alpha)$ (strictly convex)")
    ax_p.plot(np.where(g2 <= g1, x, np.nan), np.where(g2 <= g1, g2, np.nan), color="tab:orange", lw=2.8, label=r"$\Phi_{\mathrm{sII}}(\alpha)$ (strictly convex)")

    # Tangent segments at alpha_1 and alpha_2
    dx = 0.09
    ax_p.plot([a1 - dx, a1 + dx], [y1 - dg1(a1) * dx, y1 + dg1(a1) * dx], color="#0b4f8a", lw=1.8)
    ax_p.plot([a1 - dx, a1 + dx], [y1 - dg2(a1) * dx, y1 + dg2(a1) * dx], color="#a65200", lw=1.8)
    ax_p.plot([a2 - dx, a2 + dx], [y2 - dg2(a2) * dx, y2 + dg2(a2) * dx], color="#a65200", lw=1.8)
    ax_p.plot([a2 - dx, a2 + dx], [y2 - dg1(a2) * dx, y2 + dg1(a2) * dx], color="#0b4f8a", lw=1.8)
    ax_p.plot([a1, a2], [y1, y2], "ko", ms=6.5, zorder=6)

    ax_p.annotate(r"$\alpha_1$: $s_1^+ < 0 < s_1^-$ (Eutectic E)", xy=(a1, y1), xytext=(0.03, -0.02),
                  arrowprops=dict(arrowstyle="->", lw=1.1), fontsize=8.4, fontweight="bold", color="#7e2f00")
    ax_p.annotate(r"$\alpha_2$: $0 < s_2^+ < s_2^-$ (Peritectic P$^+$)", xy=(a2, y2), xytext=(0.39, 0.62),
                  arrowprops=dict(arrowstyle="->", lw=1.1), fontsize=8.4, fontweight="bold", color="#1b4f72")
    ax_p.annotate(r"Same convex $\Phi_{\mathrm{sI}}$:" + "\n" + r"$s_1^- < s_2^+$ strictly!",
                  xy=(0.48, 1.65*(0.48-0.14)**2 - 0.42), xytext=(0.24, 0.25),
                  arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.2), fontsize=8.3, color="#0b4f8a")
    ax_p.annotate("Guaranteed peak\n" + r"($s_1^+ < 0 < s_2^-$)", xy=(0.52, -0.72), xytext=(0.45, -0.98),
                  arrowprops=dict(arrowstyle="->", color="tab:orange", lw=1.2), fontsize=8.3, color="#a65200", ha="center")

    ax_p.set_xlim(0.0, 1.0)
    ax_p.set_ylim(-1.05, 0.95)
    ax_p.set_xlabel(r"Guest mole fraction $\alpha$ (lower $\Phi$ = higher $T_{\mathrm{diss}}$)")
    ax_p.set_ylabel(r"Grand-potential envelope $D(\alpha) = \min\{\Phi_{\mathrm{sI}}, \Phi_{\mathrm{sII}}\}$")
    ax_p.set_title("(a) Slope-Monotonicity Theorem: $s_1^+ < s_1^- < s_2^+ < s_2^-$", fontweight="bold", fontsize=9.8)
    ax_p.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax_p.grid(True, alpha=0.25)

    # -----------------------------------------------------------------------
    # Top Right (cols 3-5): Number-line diagram of where "0" can sit -> 10 fine types
    # -----------------------------------------------------------------------
    ax_n = fig.add_subplot(gs[0, 3:6])
    ax_n.axis("off")
    ax_n.set_xlim(0.0, 10.0)
    ax_n.set_ylim(0.0, 10.0)
    ax_n.set_title("(b) Placement of $0$ forbids EE & yields 10 exact subtypes", fontweight="bold", fontsize=9.8)

    # Draw the monotone slope line
    y_line = 7.6
    ax_n.annotate("", xy=(9.6, y_line), xytext=(0.4, y_line), arrowprops=dict(arrowstyle="->", lw=2.0, color="#222222"))
    pts = [(2.0, r"$s_1^+$"), (3.9, r"$s_1^-$"), (6.1, r"$s_2^+$"), (8.0, r"$s_2^-$")]
    # Shade the two disjoint E intervals
    ax_n.fill_between([2.0, 3.9], y_line - 0.45, y_line + 0.45, color="#f5b041", alpha=0.35)
    ax_n.fill_between([6.1, 8.0], y_line - 0.45, y_line + 0.45, color="#f5b041", alpha=0.35)
    for px, lbl in pts:
        ax_n.plot([px, px], [y_line - 0.45, y_line + 0.45], "k-", lw=2.0)
        ax_n.text(px, y_line + 0.72, lbl, ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    # Region labels above/below
    ax_n.text(1.2, y_line - 0.85, r"$0$ here" + "\n" + r"$\Rightarrow$ $\mathbf{P^+P^+}$" + "\n($p \\in \\{0,1\\}$)", ha="center", va="top", fontsize=8.4, color="#1b4f72")
    ax_n.text(2.95, y_line - 0.85, r"$0$ here" + "\n" + r"$\Rightarrow$ $\mathbf{EP^+}$" + "\n($p \\in \\{1,2\\}$)", ha="center", va="top", fontsize=8.4, color="#7e2f00", fontweight="bold")
    ax_n.text(5.0, y_line - 0.85, r"$0$ here" + "\n" + r"$\Rightarrow$ $\mathbf{P^-P^+}$" + "\n($p = 1$)", ha="center", va="top", fontsize=8.4, color="#1b4f72")
    ax_n.text(7.05, y_line - 0.85, r"$0$ here" + "\n" + r"$\Rightarrow$ $\mathbf{P^-E}$" + "\n(flip of $\\mathbf{EP^+}$)", ha="center", va="top", fontsize=8.4, color="#7e2f00")
    ax_n.text(8.8, y_line - 0.85, r"$0$ here" + "\n" + r"$\Rightarrow$ $\mathbf{P^-P^-}$" + "\n(flip of $\\mathbf{P^+P^+}$)", ha="center", va="top", fontsize=8.4, color="#1b4f72")

    # Summary box below
    summary = (
        "Exact Corollaries for $k \\in \\{1, 2\\}$ Crossings (up to $A \\leftrightarrow B$ reversal):\n"
        "• At-Most-One-Eutectic Theorem: 0 can enter at most ONE $(s_j^+, s_j^-)$ gap  $\\Rightarrow$  EE is IMPOSSIBLE.\n"
        "• Valley-free (Peritectic) family [M2026]:\n"
        "     P  ($k=1$):  P0 ($p=0$), P1 ($p=1$)           |   PP ($k=2$):  PP0 ($p=0$), PP1 ($p=1$), P$^-$P$^+$ ($p=1$)\n"
        "• Eutectic-bearing family [this work]:\n"
        "     E0 ($p=0$),  E1 ($p=1$),  E2 ($p=2$)       |   EP ($k=2$):  EP1 ($p=1$), EP2 ($p=2$)  [EP0 impossible]\n"
        "• Non-polar 3-shell Kihara verification (3,744 ideal & PR-EOS+VLE cases): 0 violations, 0 exotic crossings."
    )
    ax_n.text(
        0.2, 0.45, summary, fontsize=8.5, va="bottom", ha="left", linespacing=1.48,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8f9fa", edgecolor="#777777", lw=1.0),
    )

    # -----------------------------------------------------------------------
    # Bottom Row (6 panels): Canonical T_diss(y2) shapes for the 6 headline families
    # -----------------------------------------------------------------------
    t = np.linspace(0.0, 1.0, 300)
    panels = [
        ("P  (P0, P1)\nMonotonic Peritectic",
         0.20 + 0.55 * t - 0.15 * t**2, 0.05 + 1.10 * t - 0.20 * t**2, "#1b4f72", "No valley\n(glued)"),
        ("PP  (PP0, PP1, P$^-$P$^+$)\nRe-entrant Peritectic",
         0.25 + 0.70 * t - 0.10 * t**2, 0.15 + 1.40 * t - 1.15 * t**2, "#1b4f72", "2 crossings,\nno valley"),
        ("E0  (0 peaks)\nSimple V-Eutectic",
         0.85 - 1.35 * t + 0.25 * t**2, 0.05 + 0.25 * t + 0.55 * t**2, "#7e2f00", "2 anchored\nislands"),
        ("E1  (1 peak)\nSingle-Dome Eutectic",
         0.72 - 1.50 * t + 0.20 * t**2, -0.30 + 3.40 * t - 2.65 * t**2, "#7e2f00", "1 floating\nisland"),
        ("E2  (2 peaks)\nDouble-Dome M-Eutectic",
         0.48 + 2.20 * t - 4.40 * t**2, -1.05 + 4.90 * t - 3.60 * t**2, "#7e2f00", "2 floating\nislands!"),
        ("EP  (EP1, EP2)\nHybrid Re-entrant",
         0.68 - 0.55 * t - 0.05 * t**2, 0.42 + 1.65 * t - 2.15 * t**2, "#7e2f00", "Floating sII\n+ re-entrant"),
    ]

    for idx, (title, f1, f2, tcol, badge) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        ax.plot(t, f1, color="tab:blue", ls="--", lw=0.9, alpha=0.4)
        ax.plot(t, f2, color="tab:orange", ls="--", lw=0.9, alpha=0.4)
        ax.plot(np.where(f1 >= f2, t, np.nan), np.where(f1 >= f2, f1, np.nan), color="tab:blue", lw=2.5)
        ax.plot(np.where(f2 >= f1, t, np.nan), np.where(f2 >= f1, f2, np.nan), color="tab:orange", lw=2.5)
        # Mark crossings
        df = f1 - f2
        crs = np.where(df[:-1] * df[1:] < 0)[0]
        for c in crs:
            ax.plot(t[c], 0.5 * (f1[c] + f2[c]), "ko", ms=5.0, zorder=6)
        ax.set_xlim(-0.03, 1.03)
        top = np.maximum(f1, f2)
        lo, hi = float(np.min(top)), float(np.max(top))
        pad = 0.25 * max(hi - lo, 0.2)
        ax.set_ylim(lo - pad * 1.1, hi + pad * 1.1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["A", "B"], fontsize=8.5)
        ax.set_yticks([])
        if idx == 0:
            ax.set_ylabel(r"$T_{\mathrm{diss}}(y_2)$ (schematic)", fontsize=9.0)
        ax.set_title(title, fontsize=8.8, fontweight="bold", color=tcol, pad=5)
        badge_y = 0.78 if idx == 2 else 0.06
        badge_x = 0.50 if idx != 3 else 0.62
        ax.text(
            badge_x, badge_y, badge, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#eef6fc" if idx < 2 else "#fff5eb",
                      edgecolor="#5d8aa8" if idx < 2 else "#c97a40", alpha=0.92),
        )
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        "Mathematical Foundation & Complete 6-Family (10-Fine) Classification of Binary sI/sII Hydrate Transitions",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    out = Path(__file__).resolve().parent / "figures" / "fig1_theorem_taxonomy.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
