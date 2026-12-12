"""Supplement figures S1-S3 as vector PDFs plus 300-dpi PNGs, with the fixes of the audit's figure notes (descriptive; nothing is refitted).
 figS1_r10: Libra and other decoders' gaps to ML(RL) at r = 10 only (d = 3, 5, 7; SPAM included) and growth factors g5/g3, g7/g5 with Fieller 95% CIs,
   as draft 9.3's Fig. S1 (code/scout/fig_willow_gaps.py --r10only) but with distinct markers for d = 5 (filled square) and d = 7 (filled triangle).
   Input: results/decoder/willow/pr3/r10_posthoc/analysis/r10_results.json, keys gaps[<decoder>][<d>].{g, ci95} and growth[<decoder>][g5/g3|g7/g5].{ratio, ci95}.
 figS2_syndrome_ll: per-run z of the syndrome log-likelihood tests, d = 3, under the RL and SI1000 priors; the symlog axis spans all points, so none is clipped,
   and the legend names the priors, not decoders. Input: results/decoder/willow/final_round1/analysis/analysis.json, key syndrome.
 figS3_eps_d3: logical error per cycle per patch and basis at d = 3 (r >= 10), axis in 10^-3, with "r ≥ 10" typeset. Input: the same file, key series_eps.
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_figS1_S2_S3.py <experimental-root>/ <figs-dir>/
"""
import json, math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
root, out = sys.argv[1], sys.argv[2]
INK, INK2, MUTED, GRID, AXIS = "#111111", "#444444", "#777777", "#e3e3e0", "#9a9a95"
BLUE, ORANGE, GREEN, PURPLE = "#1f6fd1", "#e8590c", "#1b9e77", "#7b3fb5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.unicode_minus": True, "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42})
def save(fig, name):
    fig.savefig(out + name + ".pdf"); fig.savefig(out + name + ".png", dpi=300); plt.close(fig)
# ---------------------------------------------------------------- S1
RR = json.load(open(root + "results/decoder/willow/pr3/r10_posthoc/analysis/r10_results.json"))
ROWS = [("libra.rl", "Libra"), ("harmony.rl", "Harmony"), ("harmony.si1000", "Harmony, SI1000"), ("corrmatch.rl", "corr. matching"),
        ("corrmatch.si1000", "corr. matching, SI1000"), ("corr_mwpm.rl", "corr. MWPM"), ("mwpm.rl", "MWPM")]
STY = {"3": dict(marker="o", mfc="white", mec=BLUE, mew=1.3, color=BLUE), "5": dict(marker="s", mfc=ORANGE, mec=ORANGE, color=ORANGE),
       "7": dict(marker="^", mfc=GREEN, mec=GREEN, color=GREEN)}
fig, (cx, gx) = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True, gridspec_kw={"width_ratios": [1.65, 1.0]})
nc = len(ROWS)
for i, (k, lab) in enumerate(ROWS):
    y = nc - 1 - i; G = RR["gaps"][k]
    pts = [(d, G[d]["g"], G[d]["ci95"]) for d in ("3", "5", "7")]; ys = [y + 0.22, y, y - 0.22]
    cx.plot([100 * p[1] for p in pts], ys, color=AXIS, lw=1.0, zorder=1)
    for (d, g, ci), yy in zip(pts, ys):
        cx.errorbar(100 * g, yy, xerr=[[100 * (g - ci[0])], [100 * (ci[1] - g)]], ms=4.5, elinewidth=1.1, capsize=0, zorder=3, ls="none", ecolor=STY[d]["color"],
                    **{kk: v for kk, v in STY[d].items() if kk != "color"})
    gr = RR["growth"][k]
    for rk, col, mk, yy in (("g5/g3", ORANGE, "s", y + 0.13), ("g7/g5", GREEN, "^", y - 0.13)):
        rv, (lo, hi) = gr[rk]["ratio"], gr[rk]["ci95"]
        gx.errorbar(rv, yy, xerr=[[rv - lo], [hi - rv]], fmt=mk, ms=4.5, mfc=col, mec=col, ecolor=col, elinewidth=1.1, capsize=0, zorder=3)
lg = RR["growth"]["libra.rl"]["g7/g5"]
gx.annotate("%.2f [%.2f, %.2f]" % (lg["ratio"], *lg["ci95"]), (lg["ci95"][1], nc - 1 - 0.13), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK2)
cx.set_xscale("log"); cx.set_xlim(0.8, 200); cx.set_xticks([1, 2, 5, 10, 20, 50, 100, 200]); cx.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
cx.set_yticks(range(nc)); cx.set_yticklabels([l for _, l in ROWS][::-1], color=INK); cx.set_ylim(-0.6, nc - 0.4)
cx.set_xlabel("gap to ML(RL) at r = 10, SPAM included, % (95% CI)"); cx.grid(axis="y", visible=False)
for d, lab in (("3", "d = 3 (18 runs)"), ("5", "d = 5 (7 runs; rule A)"), ("7", "d = 7 (2 runs: X and Z)")):
    s = dict(STY[d]); cx.plot([], [], ls="none", ms=4.5, label=lab, **{kk: v for kk, v in s.items() if kk != "color"})
cx.legend(loc="upper right", fontsize=6.5, handletextpad=0.3)
cx.set_title("(a) gaps at r = 10", loc="left", fontsize=8)
gx.axvline(1.0, color=MUTED, lw=0.9, ls="--"); gx.set_xscale("log"); gx.set_xlim(0.4, 12); gx.set_xticks([0.5, 1, 2, 5, 10]); gx.set_xticklabels(["0.5", "1", "2", "5", "10"])
gx.xaxis.set_minor_locator(NullLocator()); gx.tick_params(labelleft=False); gx.set_xlabel("growth factor (Fieller 95% CI)"); gx.grid(axis="y", visible=False)
gx.plot([], [], "s", ms=4.5, mfc=ORANGE, mec=ORANGE, label="g₅/g₃"); gx.plot([], [], "^", ms=4.5, mfc=GREEN, mec=GREEN, label="g₇/g₅")
gx.legend(loc="lower right", fontsize=6.5, handletextpad=0.3); gx.set_title("(b) growth factors", loc="left", fontsize=8)
fig.tight_layout(w_pad=1.6); save(fig, "figS1_r10")
# ---------------------------------------------------------------- S2, S3
A = json.load(open(root + "results/decoder/willow/final_round1/analysis/analysis.json"))
syn = [x for x in A["syndrome"] if x["d"] == 3]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
def symlog_ticks(ax, vals):
    ax.set_yscale("symlog", linthresh=2)
    lo, hi = min(vals + [-2]), max(vals + [2]); ax.set_ylim(lo * 1.25 if lo < -2 else -3, hi * 1.25)
    ticks = [t for t in (-1000, -100, -10, -2, 0, 2, 10, 100, 1000) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
    ax.set_yticks(ticks); ax.set_yticklabels([("%g" % t).replace("-", "−") for t in ticks])
for ax, key, ttl in ((axs[0], "z_mean", "(a) mean of ln P(s), z"), (axs[1], "z_disp", "(b) dispersion of ln P(s), z")):
    ax.axhspan(-2, 2, color="#e8e8e5", zorder=0); allv = []
    for e, mk, col, fc, lab in (("ML.rl", "o", BLUE, "none", "RL prior"), ("ML.si1000", "s", PURPLE, PURPLE, "SI1000 prior")):
        pts = [(x["rounds"], x[key]) for x in syn if x["entity"] == e and x.get(key) is not None and math.isfinite(x[key])]
        rr, zz = zip(*pts); allv += list(zz)
        ax.plot(np.array(rr) * (0.96 if e == "ML.rl" else 1.04), zz, mk, ms=3.6, mfc=fc, mec=col, mew=0.8, alpha=0.8 if e == "ML.rl" else 0.55, label=lab, ls="none", clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(0.8, 300); ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 250])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1", "3", "10", "30", "100", "250"]); ax.set_xlabel("rounds r"); symlog_ticks(ax, allv); ax.set_title(ttl, loc="left", fontsize=8)
axs[0].set_ylabel("z (band: |z| < 2)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, handletextpad=0.3)
fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "figS2_syndrome_ll")
keys = sorted({"|".join(k.split("|")[:3]) for k in A["series_eps"] if k.startswith("d3|")})
fig, ax = plt.subplots(figsize=(6.2, 0.3 * len(keys) + 1.3))
for j, (e, mk, col, fc, lab) in enumerate((("ML.rl", "o", BLUE, "white", "ML, RL prior"), ("ML.si1000", "s", PURPLE, PURPLE, "ML, SI1000 prior"), ("libra.rl", "D", ORANGE, ORANGE, "Libra, shipped"))):
    xs, es, ys = [], [], []
    for i, s in enumerate(keys):
        f = A["series_eps"].get("%s|%s" % (s, e))
        if f: xs.append(1e3 * f["eps"]); es.append(1e3 * 1.96 * f["se_eps"]); ys.append(i + (j - 1) * 0.22)
    ax.errorbar(xs, ys, xerr=es, fmt=mk, ms=4.2, color=col, mfc=fc, mec=col, mew=1.1, elinewidth=1.0, capsize=0, label=lab, alpha=0.9 if e != "ML.si1000" else 0.6)
ax.set_yticks(range(len(keys))); ax.set_yticklabels([s.split("|", 1)[1].replace("|", "  ") for s in keys]); ax.invert_yaxis()
ax.set_xlabel("logical error per cycle, 10⁻³ (95% CI)"); ax.grid(axis="y", visible=False)
ax.set_title("d = 3, r ≥ 10, per patch and basis", loc="left", fontsize=8)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=7)
fig.tight_layout(); save(fig, "figS3_eps_d3")
print("saved S1-S3")
