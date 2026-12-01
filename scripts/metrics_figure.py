"""Schematic of the field metrics (review item of 2026-11-10): what each quantity measures.

    python scripts/metrics_figure.py

Left: a 2D shape with its true surface S, the zero level set of a quantized field S_q, the evaluation sets
(bands B_0, B_0.01, B_0.05 around S and the uniform volume set), the band around the model's own surface, and
one query point x with its distances to S and to S_q. Right: f along the normal line through x for the
full-precision and the quantized field against the true distance, marking the distance error, the
self-distance error, the change from full precision and the Eikonal residual (the slope). Synthetic data; no
model is involved. Writes paper/figures/metrics.pdf.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import INK, INK2, style  # noqa: E402

BLUE, ORANGE, GREEN, GRAY, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a9a", "#e87ba4"


def blob(t, q=False):
    r = 0.55 + 0.10 * np.cos(3 * t) + 0.05 * np.sin(5 * t)
    if q:
        r = r + 0.06 + 0.025 * np.sin(11 * t)  # displaced and slightly wavy: the quantized zero level set
    return np.stack([r * np.cos(t), 0.9 * r * np.sin(t)], -1)


def dist_to(curve, pts):
    d = np.linalg.norm(pts[:, None, :] - curve[None], axis=-1)
    return d.min(1), d.argmin(1)


def main():
    style()
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2 * np.pi, 2000)
    S, Sq = blob(t), blob(t, True)
    # The right panel (field along the normal) is off by default: it is being redesigned (docs/TODO.md).
    with_profile = "--with-profile" in sys.argv
    if with_profile:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 3.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    else:
        fig, ax = plt.subplots(figsize=(3.4, 3.6))
    # left: evaluation sets. Bands are drawn as translucent ribbons along S (width in data units).
    V = rng.uniform(-1, 1, (90, 2))
    ax.scatter(*V.T, s=4, color=GRAY, alpha=0.7, lw=0, label="volume set", zorder=1)
    ax.plot(*S.T, color=BLUE, lw=22, alpha=0.18, solid_capstyle="round", label=r"$B_{0.05}$", zorder=2)
    ax.plot(*S.T, color=BLUE, lw=7, alpha=0.45, solid_capstyle="round", label=r"$B_{0.01}$", zorder=3)
    ax.plot(*S.T, color=INK, lw=1.4, label=r"true surface $S$ ($B_0$)", zorder=5)
    ax.plot(*Sq.T, color=ORANGE, lw=7, alpha=0.3, solid_capstyle="round", label=r"band around $S_q$", zorder=4)
    ax.plot(*Sq.T, color=ORANGE, lw=1.4, ls="--", label=r"quantized zero level set $S_q$", zorder=6)
    x = np.array([0.62, 0.52])
    d, i = dist_to(S, x[None])
    dq, j = dist_to(Sq, x[None])
    ax.plot([x[0], S[i[0], 0]], [x[1], S[i[0], 1]], color=INK, lw=0.9, zorder=7)
    ax.plot([x[0], Sq[j[0], 0]], [x[1], Sq[j[0], 1]], color=ORANGE, lw=0.9, zorder=7)
    ax.scatter(*x, s=24, color=GREEN, zorder=8)
    ax.annotate(r"$x$", x + [0.04, 0.02], color=GREEN, fontsize=9)
    ax.annotate(r"$d(x)$", (x + S[i[0]]) / 2 + [-0.2, 0.04], color=INK, fontsize=8)
    ax.annotate(r"$d_{\mathrm{own}}(x)$", (x + Sq[j[0]]) / 2 + [0.03, -0.09], color=ORANGE, fontsize=8)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_title("evaluation sets", loc="left")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], marker=".", ls="", color=GRAY, ms=5, label="volume set"),
               Patch(facecolor=BLUE, alpha=0.18, label=r"$B_{0.05}$"),
               Patch(facecolor=BLUE, alpha=0.45, label=r"$B_{0.01}$"),
               Line2D([], [], color=INK, lw=1.4, label=r"true surface $S$ ($B_0$)"),
               Line2D([], [], color=ORANGE, lw=1.4, ls="--", label=r"quantized zero level set $S_q$"),
               Patch(facecolor=ORANGE, alpha=0.3, label=r"band around $S_q$")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False,
              fontsize=6.5, handlelength=1.6, borderpad=0.2, labelspacing=0.3, columnspacing=1.0)

    if with_profile:
        profile_panel(bx)
    fig.tight_layout(w_pad=1.2)
    out = ROOT / "paper" / "figures" / "metrics.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print("wrote", out)


def profile_panel(bx):
    # right: profile along the normal through x. Four levels at x, labelled in a margin with no crossings.
    s = np.linspace(-0.15, 0.40, 400)
    d_true = np.abs(s)
    f = 0.90 * s - 0.005 + 0.01 * np.sin(14 * s)
    off = 0.09
    fq = 0.80 * (s - off) + 0.02 * np.sin(20 * s) + 0.01
    bx.plot(s, d_true, color=INK, lw=1.2, ls=":", label=r"true distance $d$")
    bx.plot(s, f, color=BLUE, lw=1.4, label=r"$f$ (full precision)")
    bx.plot(s, fq, color=ORANGE, lw=1.4, ls="--", label=r"$f_q$ (quantized)")
    bx.axhline(0, color=INK2, lw=0.5)
    zq = s[np.argmin(np.abs(fq))]
    for xx, col, lab in [(0, INK, r"$S$"), (zq, ORANGE, r"$S_q$")]:
        bx.axvline(xx, color=col, lw=0.5, ls="--")
        bx.annotate(lab, (xx + 0.005, 0.44), color=col, fontsize=8, va="top")
    x0 = 0.30
    k = np.argmin(np.abs(s - x0))
    bx.axvline(x0, color=GREEN, lw=0.6, ls=":")
    bx.annotate(r"$x$", (x0 + 0.005, 0.44), color=GREEN, fontsize=8, va="top")
    levels = [(d_true[k], INK, r"$d(x)$"), (f[k], BLUE, r"$f(x)$"),
              (abs(x0 - zq), ORANGE, r"$d_{\mathrm{own}}(x)$"), (fq[k], ORANGE, r"$f_q(x)$")]
    xm = 0.44  # margin start
    for n, (y, col, lab) in enumerate(levels):
        bx.scatter([x0], [y], s=16, color=col, zorder=5, edgecolor="white", linewidth=0.5)
        yl = 0.36 - 0.075 * n  # label rows, evenly spaced in the margin
        bx.plot([x0, xm], [y, y], color=col, lw=0.5, ls=":", zorder=1)
        bx.plot([xm, xm + 0.02], [y, yl], color=col, lw=0.5, zorder=1)
        bx.annotate(lab, (xm + 0.025, yl), color=col, fontsize=7.5, va="center")
    bx.annotate("slope of $f_q$ is $\\|\\nabla f_q\\|$", (0.17, -0.04), color=ORANGE, fontsize=7, va="top")
    bx.set_xlim(-0.15, 0.60)
    bx.set_ylim(-0.15, 0.45)
    bx.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4])
    bx.spines["right"].set_visible(False)
    bx.set_xlabel("position along the normal through $x$")
    bx.set_ylabel("field value")
    bx.set_title("field along the normal", loc="left")
    bx.legend(loc="upper left", frameon=False, fontsize=6.8, bbox_to_anchor=(0.0, 0.9), labelspacing=0.3)


if __name__ == "__main__":
    main()
