"""Fig. 3 (submission version): calibration of ML's exact posteriors at d = 3 under the RL and SI1000 priors (descriptive).
Revises draft 9.3's Fig. 3 (drawn by code/decoder/analyze_willow.py, figures(), from the final round-1 analysis):
 (a) observed over predicted logical errors per leaf against the round count; RL (open blue circles) and SI1000 (filled purple squares, half
     transparent) are offset horizontally by -/+ 4% in r so neither hides the other; the +-5% band of P3 is shaded and bounded by dashed lines;
 (b) reliability on W5: observed error frequency against the predicted error probability min(P, 1 - P), pooled in bins (>= 50 shots, >= 1 error);
     the shaded band is the +-2 SD range expected if calibrated, the diagonal is labelled as perfect calibration, and the axes use a true minus sign.
Input (read only): results/decoder/willow/final_round1/analysis/analysis.json, keys calibration.leaves and calibration.pooled_bins["d3|ML.rl"|"d3|ML.si1000"].
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_fig3_calibration.py <experimental-root>/ <out-prefix without extension>
"""
import json, math, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sub_plotlib import *  # noqa
root, prefix = sys.argv[1], sys.argv[2]
R = json.load(open(root + "results/decoder/willow/final_round1/analysis/analysis.json"))["calibration"]
SUP = {str(k): v for k, v in zip("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")}
def p10(e): return "10" + "".join(SUP[c] for c in str(e).replace("-", "-")).replace("-", "⁻") if False else "10" + "".join(SUP[c] for c in str(e))
fig = Fig(prefix + ".pdf", 7.2, 2.75)
pts = {e: [(x["rounds"], x["ratio"]) for x in R["leaves"] if x["entity"] == e and x["d"] == 3 and math.isfinite(x["ratio"])] for e in ("ML.rl", "ML.si1000")}
ys = [v for e in pts for _, v in pts[e]]
ylo, yhi = 0.85, max(ys) * 1.05
A = Axes(fig, 44, 26, 150, 100 * 1.0 + 20, (0.8, 300), (ylo, yhi), "log", "lin") if False else Axes(fig, 46, 28, 200, 130, (0.8, 300), (ylo, yhi), "log", "lin")
rt = [1, 3, 10, 30, 100, 250]
yt = [t for t in (1.0, 2.0, 3.0, 4.0, 5.0) if t <= yhi]
A.frame(rt, [str(t) for t in rt], yt, ["%.0f" % t for t in yt], "rounds r", "observed / predicted logical errors", grid="y")
A.hband(0.95, 1.05, GREY, 0.35); A.hline(0.95, AXIS, 0.5, 2); A.hline(1.05, AXIS, 0.5, 2); A.hline(1.0, INK2, 0.8)
for r, v in pts["ML.si1000"]:
    A.mark(r * 1.04, v, shape="s", size=2.3, face=PURPLE, edge=PURPLE, ew=0.4, alpha=0.5)
for r, v in pts["ML.rl"]:
    A.mark(r * 0.96, v, shape="o", size=2.5, face="none", edge=BLUE, ew=0.8)
fig.text(A.l - 40, 14, "(a) observed/predicted errors per run, d = 3", 8, INK, "DVB")
legend(fig, A.l + 100, A.t + 8, [("marker", dict(shape="o", size=2.5, face="none", edge=BLUE, ew=0.8), "RL prior"),
                                  ("marker", dict(shape="s", size=2.3, face=PURPLE, edge=PURPLE, ew=0.4, alpha=0.5), "SI1000 prior"),
                                  ("box", dict(fill=GREY, alpha=0.35), "±5% band")], 6.5, handle_w=12)
B = Axes(fig, 318, 28, 190, 130, (1e-4, 0.6), (1e-4, 0.6), "log", "log")
tk = [1e-4, 1e-3, 1e-2, 1e-1]; tl = [p10(-4), p10(-3), p10(-2), p10(-1)]
tl = [t.replace("-", "−") for t in tl]
B.frame(tk, tl, tk, tl, "predicted error probability min(P, 1 − P)", "observed error frequency", grid="xy")
fig.text(B.l - 40, 14, "(b) reliability, r ∈ {10, 13, 30, 50}", 8, INK, "DVB")
bins = {}
for e in ("ML.rl", "ML.si1000"):
    b = R["pooled_bins"]["d3|" + e]
    n = [float(v) for v in b["n"]]; pr = b["pred"]; ob = b["obs"]; vv = b["var"]
    bins[e] = [(pr[i] / n[i], ob[i] / n[i], 2 * math.sqrt(vv[i]) / n[i]) for i in range(len(n)) if n[i] >= 50 and ob[i] >= 1]
rl = sorted(bins["ML.rl"])
up = [(x, x + s) for x, y, s in rl]; lo = [(x, max(x - s, 1e-5)) for x, y, s in rl]
B.poly([p[0] for p in up] + [p[0] for p in lo][::-1], [p[1] for p in up] + [p[1] for p in lo][::-1], color=GREY, lw=0.3, fill=GREY, fill_alpha=0.4, close=True)
B.poly([1e-4, 0.6], [1e-4, 0.6], color=INK2, lw=0.9, dash=(4, 2))
B.label(1.6e-3, 4.5e-4, "perfect calibration", 6.3, INK2, ha="l", rot=33)
for e, shape, face, edge, al in (("ML.si1000", "s", PURPLE, PURPLE, 0.55), ("ML.rl", "o", None, BLUE, 1.0)):
    bs = sorted(bins[e])
    B.poly([b[0] for b in bs], [b[1] for b in bs], color=edge, lw=1.0, alpha=0.6)
    for x, y, s in bs:
        B.mark(x, y, shape=shape, size=2.6, face=face, edge=edge, ew=0.8, alpha=al)
legend(fig, B.l + 100, B.t + B.h - 40, [("marker", dict(shape="o", size=2.5, face="none", edge=BLUE, ew=0.8), "RL prior"),
                                          ("marker", dict(shape="s", size=2.3, face=PURPLE, edge=PURPLE, ew=0.4, alpha=0.55), "SI1000 prior"),
                                          ("box", dict(fill=GREY, alpha=0.4), "±2 SD if calibrated")], 6.5, handle_w=12)
fig.save(); print("saved", prefix, {e: len(v) for e, v in bins.items()}, "leaf points", {e: len(v) for e, v in pts.items()}, "ymax %.2f" % yhi)
