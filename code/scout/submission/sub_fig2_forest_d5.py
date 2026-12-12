"""Fig. 2 (new, submission version): forest plot of Libra's d = 5 gap g5 (left) and of the growth Delta = ln(1 + g5) - ln(1 + g3) (right) across the
analyses of draft 9.3's Table 4, in Table 4's order (post hoc, descriptive; nothing is recomputed except Delta's 95% intervals where Table 4 gives
Delta as an estimate and SE or as a Lambda-ratio interval, via Delta = -ln(ratio) or Delta +- 1.96 SE).
Interval types are drawn distinctly: 95% CI (blue line, dot); 95% posterior interval of the contraction (purple, bars, diamond);
sensitivity limits (orange dashed, square ends; not confidence bounds; "each" = separate 95% bounds, "joint" = joint 95%); range of point estimates
over the units left out (grey bar); point estimate without interval (grey square). The band in the g5 panel is g3's 95% CI [1.21, 2.12]% on the same
round counts (g3 = 1.66%); Delta = 0 is no growth. The K2 row of Table 4 has neither g5 nor Delta and is omitted.
Inputs: the values printed in draft 9.3 Table 4 (manuscript/willow/v2.0_draft/manuscript.md, S5.5/S12 rows), typed below with their ledger rows
(R17c, R17d, V7, V15, V17, V39, V52, A1R2X, D1 labels); g3 from results/scout/revision/willow_v2d3_derived.json g3_W5.
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_fig2_forest_d5.py <experimental-root>/ <out-prefix without extension>
"""
import json, math, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sub_plotlib import *  # noqa
root, prefix = sys.argv[1], sys.argv[2]
G3 = json.load(open(root + "results/scout/revision/willow_v2d3_derived.json"))["g3_W5"]
g3lo, g3hi = G3["ci95"][0] * 100, G3["ci95"][1] * 100
nl = lambda r: -math.log(r)
BS = json.load(open(root + "results/scout/submission/b2_b4_posterior_summary.json"))["runs"]
def Q(key, lvl, f):
    b = BS["A|%s|draws100000_a0.5" % lvl][key]; return (f * b["q2.5"], f * b["q97.5"], f * b["q50"])
def dci(d, se): return (d - 1.96 * se, d + 1.96 * se, d)
# item: (type, lo, hi, pt, tag)   types: ci post lim rng pt
R = [
 ("rule A (headline)", [("ci", 4.23, 9.09, 6.66)], [("ci",) + dci(.048, .0118)]),
 ("pre-registered SE formula", [("ci", 4.33, 8.99, 6.66)], [("ci",) + dci(.048, .011)]),
 ("rule B", [("ci", 2.50, 7.03, 4.76)], [("ci",) + dci(.030, .011)]),
 ("no exclusion", [("ci", 3.92, 8.10, 6.01)], [("ci",) + dci(.042, .010)]),
 ("clustered by series", [("ci", 3.81, 9.51, 6.66)], [("ci", nl(.979), nl(.928), .048)]),
 ("random effects", [("ci", 2.44, 7.66, 5.05)], [("ci", nl(.992), nl(.944), .033)]),
 ("one run left out", [("rng", 5.93, 7.38, None)], [("rng", .041, .055, None)]),
 ("one round count left out", [("rng", 4.99, 11.00, None)], [("rng", .032, .090, None)]),
 ("one patch left out", [("rng", 5.53, 7.32, None)], [("rng", .037, .054, None)]),
 ("clustered by patch", [("ci", 2.63, 10.69, 6.66)], [("ci", nl(.989), nl(.919), .048)]),
 ("re-decoding outside the band", [("lim", 7.06, 8.83, 7.18), ("lim", 6.11, 9.83, None)], [("lim", .052, .068, .053), ("lim", .043, .077, None)]),
 ("same, no exclusion", [("lim", 6.16, 7.94, 6.30)], [("lim", .043, .060, .045)]),
 ("re-decoding, rates per round count", [("lim", -1.94, 15.82, None), ("lim", -4.50, 20.22, None)], [("lim", -.036, .130, None), ("lim", -.063, .168, None)]),
 ("targeted re-decoding check", [("lim", 2.65, 20.86, 6.31), ("lim", 1.80, 19.57, 5.44)], [("lim", .010, .173, None), ("lim", .001, .162, None)]),
 ("re-decoding, strata combined", [("pt", 7.18, 7.18, 7.18), ("pt", 6.75, 6.75, 6.75), ("pt", 6.58, 6.58, 6.58)], [("pt", .053, .053, .053), ("pt", .049, .049, .049), ("pt", .047, .047, .047)]),
 ("independent contraction, 3,838 shots", [("post",) + Q("g5_with_shot_noise", "cells", 100), ("post",) + Q("g5_with_shot_noise", "pooled", 100)], [("post",) + Q("Delta_g3_fixed", "cells", 1), ("post",) + Q("Delta_g3_fixed", "pooled", 1)]),
 ("independent contraction, first 2,500", [("post", -0.91, 16.33, 6.81), ("post", 5.42, 13.20, 9.00)], [("post", -.026, .135, .049), ("post", .036, .107, .070)]),
]
n = len(R); pitch = 21.0; top = 40.0
fig = Fig(prefix + ".pdf", 7.2, (top + n * pitch + 78) / 72)
A = Axes(fig, 178, top, 190, n * pitch, (-6, 22), (-0.5, n - 0.5)); B = Axes(fig, 394, top, 112, n * pitch, (-0.075, 0.18), (-0.5, n - 0.5))
A.frame([0, 5, 10, 15, 20], ["0", "5", "10", "15", "20"], None, None, "g₅, % (Libra's gap to ML at d = 5)", None, grid="x", spines="b")
B.frame([0, 0.05, 0.1, 0.15], ["0", "0.05", "0.10", "0.15"], None, None, "Δ = ln(1 + g₅) − ln(1 + g₃)", None, grid="x", spines="b")
fig.text(A.l - 170, top - 14, "(a) g₅ across the d = 5 checks", 8, INK, "DVB"); fig.text(B.l - 6, top - 14, "(b) growth Δ", 8, INK, "DVB")
A.label(g3hi, n - 0.5, "g₃ 95% CI", 5.8, BLUE, ha="l", dx=3, dy=-5)
def draw(ax, it, y, per="x"):
    t, lo, hi, pt = it
    if t == "ci":
        ax.hspan(y, lo, hi, BLUE, 1.2); ax.mark(pt, y, shape="o", size=2.6, face=BLUE, edge=BLUE)
    elif t == "post":
        ax.hspan(y, lo, hi, PURPLE, 1.2, caps="bar", cap_h=2.4); ax.mark(pt, y, shape="D", size=2.2, face=PURPLE, edge=PURPLE)
    elif t == "lim":
        ax.hspan(y, lo, hi, ORANGE, 1.1, caps="sq", dash=(2.5, 1.5))
        if pt is not None: ax.mark(pt, y, shape="o", size=2.2, face=None, edge=ORANGE, ew=1.0)
    elif t == "rng":
        ax.hspan(y, lo, hi, GREY, 4.5, alpha=0.65)
    elif t == "pt":
        ax.mark(pt, y, shape="s", size=2.3, face=INK2, edge=INK2)
for i in range(0, n, 2):
    fig.rect(10, A.Y(n - 1 - i) - pitch / 2, B.l + B.w - 10 + 6, pitch, fill="#f3f3f1")
A.vband(g3lo, g3hi, BLUE, 0.22); A.vline(G3["g"] * 100, BLUE, 0.6, 2)
B.vline(0, INK, 1.0)
TAGS = {"re-decoding outside the band": ["pooled", "τ₃-only"], "re-decoding, rates per round count": ["each", "joint"], "targeted re-decoding check": ["rule A", "no excl."],
        "re-decoding, strata combined": ["pooled", "run wts", "per round"], "independent contraction, 3,838 shots": ["per cell", "pooled"], "independent contraction, first 2,500": ["per cell", "pooled"]}
for i, (lab, ga, da) in enumerate(R):
    y = n - 1 - i
    fig.text(A.l - 8, A.Y(y), lab, 6.8, INK, ha="r", va="m")
    k = len(ga); offs = [0.0] if k == 1 else [(0.5 - j / (k - 1)) * 0.6 for j in range(k)]
    for j, (it, o) in enumerate(zip(ga, offs)):
        draw(A, it, y + o)
        if lab in TAGS:
            tg = TAGS[lab][j]
            if it[2] > 14: A.label(it[1], y + o, tg, 5.2, INK2, ha="r", dx=-4)
            else: A.label(it[2], y + o, tg, 5.2, INK2, ha="l", dx=4)
    for it, o in zip(da, offs): draw(B, it, y + o)
ly = top + n * pitch + 44
legend(fig, 14, ly, [("span", dict(color=BLUE, marker=dict(shape="o", size=2.6, face=BLUE, edge=BLUE)), "95% CI"),
                      ("span", dict(color=PURPLE, caps="bar", marker=dict(shape="D", size=2.2, face=PURPLE, edge=PURPLE)), "95% posterior interval")], 6.3)
legend(fig, 150, ly, [("span", dict(color=ORANGE, caps="sq", dash=(2.5, 1.5), marker=dict(shape="o", size=2.2, face=None, edge=ORANGE, ew=1.0)), "sensitivity limits (not a CI)"),
                       ("span", dict(color=GREY, lw=4.5), "range of estimates over units left out")], 6.3)
legend(fig, 340, ly, [("marker", dict(shape="s", size=2.3, face=INK2, edge=INK2), "estimate, no interval"),
                       ("box", dict(fill=BLUE, alpha=0.16), "g₃ 95% CI, 1.21–2.12%")], 6.3)
fig.save(); print("saved", prefix, n, "rows")
