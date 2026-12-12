"""Fig. 1 (submission version): every decoder's paired gap to ML(RL) on W5 at d = 3 and 5, with the independent contraction's interval
for Libra's d = 5 gap and the four decoders whose growth holds without the equal-rate assumption marked (post hoc, descriptive).

Revises draft 9.3's Fig. 1 (code/scout/fig_willow_gaps.py): panel (a) is labelled "(a) gap to ML, % (95% CI)"; Libra's d = 5 gap from the
independent boundary-MPS contraction is added as a bracket (median [95% posterior interval with shot noise], rates per cell, 1e5 draws: 6.36% [0.95, 11.83]%) and, in
panel (b), the same bracket as a paired Lambda ratio at g3's estimate; a check mark flags Harmony, correlated matching, correlated MWPM and
MWPM, whose growth per round count holds (each one's joint-95% floor of g5 exceeds the upper 95% limit of its g3, and Delta's 95% CI at the
floor excludes 0; Table S24). Libra's rounds are {10, 30, 50}, the others' {10, 13, 30, 50}; Tesseract's d = 5 is on {10, 13, 30} (no text in the figure; the caption says so).
Inputs (read only): results/decoder/willow/final_round1/final_round1.json entry7_se["pooled_gaps_W5:d<d>|<decoder>.rl vs ML.rl"] (rule A, entry 7's SE);
results/scout/submission/b2_b4_posterior_summary.json runs["A|cells|draws100000_a0.5"].{g5_with_shot_noise, lambda_ratio_g3_fixed}.
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_fig1_gaps.py <experimental-root>/ <out-prefix without extension>
"""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sub_plotlib import *  # noqa: F401,F403

root, prefix = sys.argv[1], sys.argv[2]
E7 = json.load(open(root + "results/decoder/willow/final_round1/final_round1.json"))["entry7_se"]
BS = json.load(open(root + "results/scout/submission/b2_b4_posterior_summary.json"))["runs"]["A|cells|draws100000_a0.5"]
Z95 = 1.959963984540054
ROWS = [("libra", "Libra"), ("tesseract", "Tesseract †"), ("harmony", "Harmony"), ("corrmatch", "corr. matching"),
        ("corr_mwpm", "corr. MWPM"), ("mwpm", "MWPM"), ("beliefmatch", "BeliefMatching")]
HOLDS = {"harmony", "corrmatch", "corr_mwpm", "mwpm"}
rows = []
for a, lab in ROWS:
    e3 = E7["pooled_gaps_W5:d3|%s.rl vs ML.rl" % a]; e5 = E7.get("pooled_gaps_W5:d5|%s.rl vs ML.rl" % a)
    r = {"key": a, "label": lab, "g3": e3["g"], "ci3": e3["ci95"]}
    if e5:
        lr = (1 + e3["g"]) / (1 + e5["g"])
        se = math.hypot(e3["se"] / (1 + e3["g"]), e5["se"] / (1 + e5["g"]))
        r.update(g5=e5["g"], ci5=e5["ci95"], ratio=lr, rci=[lr * math.exp(-Z95 * se), lr * math.exp(Z95 * se)])
    rows.append(r)
g3L = rows[0]["g3"]
cg, clo, chi = BS["g5_with_shot_noise"]["q50"], BS["g5_with_shot_noise"]["q2.5"], BS["g5_with_shot_noise"]["q97.5"]
LR = BS["lambda_ratio_g3_fixed"]
cr = [LR["q2.5"], LR["q50"], LR["q97.5"]]   # Lambda ratio: lower, median, upper (g3 at its estimate)

fig = Fig(prefix + ".pdf", 7.2, 3.95)
nc = len(rows); pitch = 30.0; top = 38.0
ax = Axes(fig, 92, top, 238, nc * pitch, (0.8, 200), (-0.5, nc - 0.5), "log", "lin")
bx = Axes(fig, 372, top, 92, nc * pitch, (0.6, 1.04), (-0.5, nc - 0.5), "lin", "lin")
yrow = lambda i: nc - 1 - i
xt = [1, 2, 5, 10, 20, 50, 100]
ax.frame(xt, [str(t) for t in xt], None, None, "gap to ML(RL), %", None, grid="x", minor_x=[3, 4, 6, 7, 8, 9, 30, 40, 60, 70, 80, 90, 200])
bx.frame([0.6, 0.7, 0.8, 0.9, 1.0], ["0.6", "0.7", "0.8", "0.9", "1.0"], None, None, "Λ(decoder) / Λ(ML(RL)), 95% CI", None, grid="x", spines="b")
fig.text(ax.l - 85, top - 12, "(a) gap to ML, % (95% CI)", 8, INK, "DVB")
fig.text(bx.l - 12, top - 12, "(b) paired Λ ratio", 8, INK, "DVB")
for i, r in enumerate(rows):
    y = yrow(i)
    fig.text(ax.l - 6, ax.Y(y), r["label"], 7.5, INK, ha="r", va="m")
    ax.mark(r["g3"] * 100, y + 0.0, shape="o", size=3.6, face=None, edge=BLUE, ew=1.2)
    ax.hspan(y, r["ci3"][0] * 100, r["ci3"][1] * 100, BLUE, 1.1)
    if "g5" in r:
        ax.poly([r["g3"] * 100, r["g5"] * 100], [y, y], color=AXIS, lw=0.8)
        ax.hspan(y, r["ci5"][0] * 100, r["ci5"][1] * 100, ORANGE, 1.1)
        ax.mark(r["g5"] * 100, y, shape="o", size=3.6, face=ORANGE, edge=ORANGE)
        ax.mark(r["g3"] * 100, y, shape="o", size=3.6, face=None, edge=BLUE, ew=1.2)
        bx.hspan(y, r["rci"][0], r["rci"][1], INK2, 1.1)
        bx.mark(r["ratio"], y, shape="o", size=3.4, face=INK2, edge=INK2)
        bx.label(r["ratio"], y, "%.3f" % r["ratio"], 6.3, INK2, ha="c", dy=-8.5)
    else:
        bx.label(0.62, y, "d = 3 only", 6.5, MUTED, ha="l")
    if r["key"] in HOLDS:
        fig.text(bx.l + bx.w + 16, bx.Y(y), "✓", 9, GREEN, "DVB", ha="c", va="m")
    if r["key"] == "libra":
        yb = y - 0.36
        ax.hspan(yb, clo * 100, chi * 100, PURPLE, 1.1, caps="bar", cap_h=2.6)
        ax.mark(cg * 100, yb, shape="D", size=2.5, face=PURPLE, edge=PURPLE)
        ax.label(chi * 100, yb, "contraction %.2f [%.2f, %.2f]" % (cg * 100, clo * 100, chi * 100), 6.0, PURPLE, ha="l", dx=3)
        bx.hspan(yb, cr[0], cr[2], PURPLE, 1.1, caps="bar", cap_h=2.6)
        bx.mark(cr[1], yb, shape="D", size=2.5, face=PURPLE, edge=PURPLE)
bx.vline(1.0, MUTED, 0.8, 3)
fig.text(bx.l + bx.w + 16, top - 14, "growth holds", 6.2, GREEN, "DVB", ha="c")
fig.text(bx.l + bx.w + 16, top - 6.5, "per round", 6.2, GREEN, "DVB", ha="c")
fig.text(bx.l + bx.w + 16, top + 1, "count ✓", 6.2, GREEN, "DVB", ha="c")
legend(fig, ax.l + 150, ax.Y(0) - 10, [
    ("marker", dict(shape="o", size=3.6, face=None, edge=BLUE, ew=1.2), "d = 3"),
    ("marker", dict(shape="o", size=3.6, face=ORANGE, edge=ORANGE), "d = 5 (rule A)"),
    ("span", dict(color=PURPLE, caps="bar", marker=dict(shape="D", size=2.5, face=PURPLE, edge=PURPLE)), "Libra d = 5, contraction")], 6.3)
fig.save()
print("saved", prefix, "libra contraction g5 %.4f [%.4f, %.4f] ratio %.4f [%.4f, %.4f]" % (cg, clo, chi, cr[1], cr[0], cr[2]))
for r in rows:
    print(r["label"], "g3 %.4f" % r["g3"], ("g5 %.4f ratio %.3f [%.3f, %.3f]" % (r["g5"], r["ratio"], *r["rci"])) if "g5" in r else "")
