"""Three figures of the submission (descriptive; nothing is refitted):
 fig4_calibration_vs_accuracy (new): one point per refit of Table 5 (a temperature, T-hat, D-hat, S-hat, T-hat_mech, D-hat_mech): the share of RL's
   calibration excess removed (x, %) against the held-out change in errors m against ML(RL) (y, %; positive = the refit decodes better), with 95% CIs
   where Table 5 gives them. Values are those printed in draft 9.3's Table 5 (ledger rows N9*, R46*; T-hat_mech on its 12 converged series; the
   temperature changes no decision, so m = 0 exactly and it has no CI).
 figS4_lambda_d3d5: draft 9.3's Fig. 2 (code/scout/fig_willow_lambda_d3d5_matched.py) re-rendered as a vector PDF without an in-panel title.
   Inputs: results/scout/revision/willow_v2d3_derived.json matched_fig2.A; code/decoder/willow_reported.json table_S1_fig1d.nn.
 figS5_decomposition: draft 9.3's Fig. 4 re-rendered as a vector PDF without a title; labels follow the text (ML(RL), ML(T-hat)).
   Input: results/decoder/willow/final_round1/analysis/analysis.json decomposition.pooled.
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_fig4_s4_s5.py <experimental-root>/ <figs-dir>/
"""
import json, math, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sub_plotlib import *  # noqa
root, out = sys.argv[1], sys.argv[2]
Z95 = 1.959963984540054
# ---------------------------------------------------------------- fig 4
P = [("temperature", 89.9, (88.5, 91.2), 0.0, None, "r", -7, -9),
     ("joint-likelihood fit, class scales", 1.0, (-0.05, 2.0), -0.41, (-0.59, -0.23), "l", 7, -17),
     ("outcome fit, class scales", 85.4, (84.1, 86.8), 0.61, (0.44, 0.78), "r", -7, -8),
     ("syndrome fit, class scales (matched)", 0.0, (-1.0, 1.1), -0.69, (-0.86, -0.51), "l", 7, 15),
     ("syndrome fit, per template", 46.5, (45.0, 48.0), -0.62, (-0.94, -0.31), "l", 7, -2),
     ("outcome fit, per template", 85.6, (84.2, 87.0), 3.92, (3.69, 4.16), "r", -7, 10)]
fig = Fig(out + "fig4_calibration_vs_accuracy.pdf", 4.3, 3.4)
A = Axes(fig, 48, 14, 215, 190, (-8, 102), (-1.9, 4.6))
A.frame([0, 20, 40, 60, 80, 100], ["0", "20", "40", "60", "80", "100"], [-1, 0, 1, 2, 3, 4], ["−1", "0", "+1", "+2", "+3", "+4"],
        "share of RL's calibration excess removed, % (95% CI)", "held-out change in errors m, % (95% CI)", grid="xy")
A.hline(0, INK, 1.0)
for lab, x, xc, y, yc, ha, dx, dy in P:
    A.hspan(y, xc[0], xc[1], BLUE, 1.0)
    if yc: A.vspan(x, yc[0], yc[1], BLUE, 1.0)
    col = ORANGE if y > 0.2 else (GREY if y == 0 else BLUE)
    A.mark(x, y, shape="o", size=3.3, face=BLUE if y != 0 else None, edge=BLUE, ew=1.1)
    A.label(x, y, lab, 6.5, INK, ha=ha, dx=dx, dy=dy)
fig.save()
# ---------------------------------------------------------------- fig S4
M = json.load(open(root + "results/scout/revision/willow_v2d3_derived.json"))["matched_fig2"]["A"]
NN = json.load(open(root + "code/decoder/willow_reported.json"))["table_S1_fig1d"]["nn"]
PR = M["paired_ratio"]
fig = Fig(out + "figS4_lambda_d3d5.pdf", 4.4, 3.3)
A = Axes(fig, 46, 14, 188, 190, (2.5, 5.5), (2.4e-3, 9e-3), "lin", "log")
yt = [3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3]
A.frame([3, 5], ["3", "5"], yt, ["3", "4", "5", "6", "7", "8"], "code distance d", "mean error per cycle, 10⁻³ (95% CI)", grid="y")
for who, lab, shape, col, dx in (("ml", "ML(RL), ours", "o", BLUE, -0.07), ("libra", "Libra, shipped", "s", ORANGE, 0.07)):
    ys = [M["3"]["eps_" + who], M["5"]["eps_" + who]]; es = [Z95 * M["3"]["se_" + who], Z95 * M["5"]["se_" + who]]
    A.poly([3 + dx, 5 + dx], ys, color=col, lw=1.4)
    for d, y, e in zip((3, 5), ys, es):
        A.vspan(d + dx, y - e, y + e, col, 1.1); A.mark(d + dx, y, shape=shape, size=3.2, face=col, edge=col)
yn = [NN["eps3"][0], NN["eps5"][0]]; en = [Z95 * NN["eps3"][1], Z95 * NN["eps5"][1]]
A.poly([3, 5], yn, color=GREEN, lw=1.0, dash=(3, 2))
for d, y, e in zip((3, 5), yn, en):
    A.vspan(d, y - e, y + e, GREEN, 1.0); A.mark(d, y, shape="D", size=2.4, face=GREEN, edge=GREEN)
legend(fig, A.l + 70, A.t + 34, [("span", dict(color=BLUE, marker=dict(shape="o", size=3.2, face=BLUE, edge=BLUE)), "ML(RL), ours: Λ₃/₅ = %.2f" % M["Lambda_ml"]),
                                  ("span", dict(color=ORANGE, marker=dict(shape="s", size=3.2, face=ORANGE, edge=ORANGE)), "Libra, shipped: Λ₃/₅ = %.2f" % M["Lambda_libra"]),
                                  ("span", dict(color=GREEN, dash=(3, 2), marker=dict(shape="D", size=2.4, face=GREEN, edge=GREEN)), "NN, reported [1] (all r)")], 6.3, handle_w=16)
fig.text(A.l + A.w - 2, A.t + 8, "paired Λ(Libra)/Λ(ML) = %.3f [%.3f, %.3f]" % (PR["ratio"], PR["ci95"][0], PR["ci95"][1]), 6.3, INK, ha="r")
fig.save()
# ---------------------------------------------------------------- fig S5
D = json.load(open(root + "results/decoder/willow/final_round1/analysis/analysis.json"))["decomposition"]["pooled"]
nl = D["n_leaves_with_libra"]
rows = [("mismatch: ML(RL) vs ML(fit), %d runs" % D["n_leaves"], D["mismatch"]), ("mismatch, %d runs with Libra" % nl, D["mismatch_libra_leaves"]),
        ("suboptimality: Libra vs ML(RL), %d runs" % nl, D["suboptimality"]), ("total: Libra vs ML(fit), %d runs" % nl, D["total"])]
fig = Fig(out + "figS5_decomposition.pdf", 6.2, 2.2)
A = Axes(fig, 200, 10, 250, 100, (-4, 7.4), (-0.6, 3.6))
A.frame([-3, -2, -1, 0, 1, 2, 3], ["−3", "−2", "−1", "0", "+1", "+2", "+3"], None, None, "held-out logical errors, % of ML(fit)'s errors (95% CI)", None, grid="x", spines="b")
A.vband(-3, 3, GREY, 0.2); A.vline(0, INK, 0.9)
for i, (lab, v) in enumerate(rows):
    y = 3 - i
    fig.text(A.l - 8, A.Y(y), lab, 6.8, INK, ha="r", va="m")
    A.hspan(y, 100 * v["ci95"][0], 100 * v["ci95"][1], INK, 1.2); A.mark(100 * v["rel"], y, shape="o", size=2.3, face=INK, edge=INK)
    A.label(3.4, y, ("%+.2f [%+.2f, %+.2f]" % (100 * v["rel"], 100 * v["ci95"][0], 100 * v["ci95"][1])).replace("-", "−"), 6.3, INK2, ha="l")
A.label(3, 3.55, "±3% margin", 5.8, INK2, ha="r", dy=-1)
fig.save(); print("saved fig4, S4, S5")
