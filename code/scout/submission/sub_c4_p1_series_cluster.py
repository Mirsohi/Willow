#!/usr/bin/env python3
"""P1's gap g3 (Libra against ML(RL) at d = 3, 13 round counts, 18 series) with the series as the unit of inference (post hoc,
descriptive; nothing is decoded). The fixed-effect p-value of the text, 2.9e-63, comes from entry 7's delta-method SE, which treats
the 13-round-count fits as exact conditional on the series and ignores that the 18 series differ by more than their errors allow
(Cochran's Q = 92 on 17 df). This script gives, from the same inputs and the same estimator:
  (a) the fixed-effect g and entry 7's SE and p, rebuilt as a check (must equal results/decoder/willow/supplementary/p1_se_covariance.json,
      key full_delta_method_inflated);
  (b) a series-cluster interval, g = sum(delta_s) / sum(eps_s) with CR1 SE (u_s = delta_s - g eps_s), t on 17 df, and CR2 with
      Satterthwaite df (each score times (1 - eps_s / sum(eps))^(-1/2));
  (c) random effects over the series' relative gaps rel_s = delta_s / eps_s: DerSimonian-Laird with the Hartung-Knapp-Sidik-Jonkman
      t interval on 17 df, and Cochran's Q.
It rebuilds each series' (beta, b_M, variances) with the frozen functions of code/decoder/supplementary/p1_se_covariance.py, imported
read-only, from the stored per-shot decode summaries (results/decoder/willow/decode/ and plan.json).
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_c4_p1_series_cluster.py <experimental-root>/ <out.json>

"""
import importlib.util
import json
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
from scipy import stats

root, out = sys.argv[1], sys.argv[2]
RES = root + "results/decoder/willow"
sys.path.insert(0, root + "code/decoder")
spec = importlib.util.spec_from_file_location("p1se", root + "code/decoder/supplementary/p1_se_covariance.py")
P1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(P1)
AW = P1.AW


def chi2_sf(x, k):
    """Upper tail of chi-square(k) by the regularised incomplete gamma (series / continued fraction)."""
    a = k / 2.0; x = x / 2.0
    if x < a + 1:
        s = t = 1.0 / a; n = a
        for _ in range(2000):
            n += 1; t *= x / n; s += t
            if abs(t) < abs(s) * 1e-16:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b = x + 1 - a; c = 1e300; d = 1.0 / b; h = d
    for i in range(1, 2000):
        an = -i * (i - a); b += 2; d = an * d + b; d = d if abs(d) > 1e-300 else 1e-300
        c = b + an / c; c = c if abs(c) > 1e-300 else 1e-300
        d = 1.0 / d; de = d * c; h *= de
        if abs(de - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def main():
    plan = json.load(open(os.path.join(RES, "plan.json")))
    PR = AW.planned_rounds(plan)
    dec_root = os.path.join(RES, "decode")
    pair_pts = {}
    for dp, dn, fn in os.walk(dec_root):
        if "summary.json" not in fn or os.path.basename(dp) != "rl":
            continue
        rel = os.path.relpath(os.path.dirname(dp), dec_root)
        obs, ents, ml, info, shipped = AW.load_leaf(RES, rel, ["rl"])
        meta = info.get("meta") or {}
        if meta.get("distance") != 3 or P1.A_ENT not in ents or P1.M_ENT not in ents:
            continue
        c = AW.count2(ents[P1.A_ENT], ents[P1.M_ENT], obs)
        if c["n"]:
            pair_pts.setdefault((3, meta["patch"], meta["basis"]), {})[info["rounds"]] = c
    S, keys = [], []
    for key in sorted(pair_pts):
        both = (PR.get(key + (P1.A_ENT,)) or set()) & (PR.get(key + (P1.M_ENT,)) or set())
        window = tuple(sorted(x for x in both if x >= 10))
        sp = P1.series_params(pair_pts[key], window)
        if sp["frozen"] and sp["frozen"]["complete"]:
            S.append(sp); keys.append("%s/%s" % (key[1], key[2]))
    n = len(S)
    V = [s["inflated"] for s in S]
    eps = np.array([(1 - math.exp(s["bM"])) / 2 for s in S])
    dl = np.array([(math.exp(s["bM"]) - math.exp(s["bM"] + s["beta"])) / 2 for s in S])
    vd, ve, cde = np.empty(n), np.empty(n), np.empty(n)
    for i, (s, v) in enumerate(zip(S, V)):
        dd_db = -math.exp(s["bM"] + s["beta"]) / 2; dd_dm = dl[i]; de_dm = -math.exp(s["bM"]) / 2
        vd[i] = dd_db ** 2 * v["var_beta"] + dd_dm ** 2 * v["var_bM"] + 2 * dd_db * dd_dm * v["cov"]
        ve[i] = de_dm ** 2 * v["var_bM"]
        cde[i] = dd_db * de_dm * v["cov"] + dd_dm * de_dm * v["var_bM"]
    D, E = dl.mean(), eps.mean(); g = D / E
    var = vd.sum() / n ** 2 / E ** 2 + D ** 2 * ve.sum() / n ** 2 / E ** 4 - 2 * D * cde.sum() / n ** 2 / E ** 3
    se7 = math.sqrt(var); z = g / se7
    stored = json.load(open(RES + "/supplementary/p1_se_covariance.json"))["full_delta_method_inflated"]
    res = {"label": "post hoc, descriptive", "series": n, "series_keys": keys, "points_per_series": sorted({s["npts"] for s in S}),
           "check_vs_stored": {"g": g - stored["g"], "se": se7 - stored["se"]},
           "fixed_effect": {"g": g, "se": se7, "z": z, "p_two_sided_normal": math.erfc(abs(z) / math.sqrt(2)), "stored_p": stored["p"]}}
    # (b) series clusters
    r = dl - g * eps; Sg = eps.sum()
    se1 = math.sqrt(n / (n - 1) * np.sum(r ** 2)) / Sg
    t1 = g / se1; tq = stats.t.ppf(0.975, n - 1)
    k = 1 / np.sqrt(1 - eps / Sg)
    se2 = math.sqrt(np.sum((k * r) ** 2)) / Sg
    G = (np.outer(k, k) * (np.diag(eps) - np.outer(eps, eps) / Sg)) / Sg ** 2
    df2 = np.trace(G) ** 2 / np.sum(G ** 2); tq2 = stats.t.ppf(0.975, df2)
    res["series_cluster_cr1"] = {"g": g, "se": se1, "df": n - 1, "t": t1, "p_two_sided": 2 * stats.t.sf(abs(t1), n - 1), "ci95": [g - tq * se1, g + tq * se1]}
    res["series_cluster_cr2"] = {"g": g, "se": se2, "df": float(df2), "t": g / se2, "p_two_sided": 2 * stats.t.sf(abs(g / se2), df2), "ci95": [g - tq2 * se2, g + tq2 * se2]}
    # (c) random effects (DerSimonian-Laird, HKSJ)
    rel = dl / eps
    v = (vd - 2 * rel * cde + rel ** 2 * ve) / eps ** 2
    w = 1 / v; mu_fe = np.sum(w * rel) / np.sum(w)
    Q = float(np.sum(w * (rel - mu_fe) ** 2)); Cc = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (n - 1)) / Cc); ws = 1 / (v + tau2); mu = float(np.sum(ws * rel) / np.sum(ws))
    se_re = math.sqrt(1 / np.sum(ws)); se_hk = math.sqrt(float(np.sum(ws * (rel - mu) ** 2)) / ((n - 1) * np.sum(ws)))
    res["random_effects"] = {"Q": Q, "df": n - 1, "p_Q": chi2_sf(Q, n - 1), "I2": max(0.0, (Q - (n - 1)) / Q), "tau": math.sqrt(tau2),
                             "mu_re": mu, "se_dl": se_re, "p_two_sided_normal": math.erfc(abs(mu / se_re) / math.sqrt(2)),
                             "se_hksj": se_hk, "t_hksj": mu / se_hk, "p_two_sided_hksj_t": 2 * stats.t.sf(abs(mu / se_hk), n - 1),
                             "ci95_hksj_t": [mu - tq * se_hk, mu + tq * se_hk], "fixed_effect_mean_rel": float(mu_fe)}
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("series", n, "check", res["check_vs_stored"])
    print("fixed", res["fixed_effect"])
    print("cr1", res["series_cluster_cr1"]); print("cr2", res["series_cluster_cr2"]); print("re", res["random_effects"])


main()
