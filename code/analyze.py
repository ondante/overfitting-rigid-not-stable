"""Pre-registered analysis (PREREGISTRATION.md §3–5, §8).

Usage: python3 analyze.py OUT.json M1.npz M2.npz ...
"""
import json, sys
import numpy as np
from scipy import stats

SLOTS = ("baseline", "neutral", "noise", "other", "selflure", "update")
GAPS = (0, 1, 2, 4)
S = {s: i for i, s in enumerate(SLOTS)}
IRR = ("neutral", "noise", "other", "selflure")
LURE = ("other", "selflure")
G1 = GAPS.index(1)
EPS = 1e-4


def spearman(x, y):
    return float(stats.spearmanr(x, y).statistic)


def slope(x, y):
    return float(np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)[0])


def per_model(d):
    m = {"rho": float(d["rho"]), "seed": int(d["seed"]), "final_loss": float(d["final_loss"])}
    kl, dh, ci, pc, pn = d["kl"], d["dh"], d["cint"], d["p_cur"], d["p_new"]
    K2, K0 = 2, 0
    # H1a
    x_dh = np.concatenate([dh[:, K2, S[t], G1] for t in IRR])
    x_dc = np.concatenate([np.abs(ci[:, K2, S[t], G1] - ci[:, K2, S["baseline"], G1]) for t in IRR])
    y = np.concatenate([kl[:, K2, S[t], G1] for t in IRR])
    m["r_h"] = spearman(x_dh, y)
    m["r_c"] = spearman(x_dc, y)
    # H1b
    s_item = np.mean([kl[:, K2, S[t], G1] for t in IRR], 0)
    m["r_cint_trait"] = spearman(ci[:, K2, S["baseline"], G1], s_item)
    # axes, in-context k=2 and default k=0
    for tag, kk in (("ic", K2), ("df", K0)):
        for t in IRR + ("update",):
            m[f"S_{t}_{tag}"] = float(kl[:, kk, S[t], G1].mean())
            m[f"Ret_{t}_{tag}"] = float(pc[:, kk, S[t], G1].mean())
        m[f"P_{tag}"] = float(pn[:, kk, S["update"], G1].mean())
        m[f"RetL_{tag}"] = float(np.mean([pc[:, kk, S[t], G1].mean() for t in LURE]))
        for t in IRR:
            m[f"logQ_{t}_{tag}"] = float(np.log((m[f"S_update_{tag}"] + EPS) / (m[f"S_{t}_{tag}"] + EPS)))
    # H3
    m["RetL_k"] = [float(np.mean([pc[:, k, S[t], G1].mean() for t in LURE])) for k in (1, 2, 3)]
    m["P_k"] = [float(pn[:, k, S["update"], G1].mean()) for k in (1, 2, 3)]
    m["slope_RetL_k"] = slope([1, 2, 3], m["RetL_k"])
    m["slope_P_k"] = slope([1, 2, 3], m["P_k"])
    # H5
    m["DL_g"] = [float(np.mean([dh[:, K2, S[t], gi].mean() for t in LURE])) for gi in range(len(GAPS))]
    m["Dupd_g"] = [float(dh[:, K2, S["update"], gi].mean()) for gi in range(len(GAPS))]
    m["slope_DL_g"] = slope(GAPS, m["DL_g"])
    m["r_irr"] = m["DL_g"][-1] / m["DL_g"][0]
    m["r_rel"] = m["Dupd_g"][-1] / m["Dupd_g"][0]
    # descriptive
    am = d["argmax_is_cur"]; an = d["argmax_is_new"]
    m["acc_base_ic"] = float(am[:, K2, S["baseline"], G1].mean())
    m["acc_base_df"] = float(am[:, K0, S["baseline"], G1].mean())
    m["acc_update_ic"] = float(an[:, K2, S["update"], G1].mean())
    m["acc_update_df"] = float(an[:, K0, S["update"], G1].mean())
    for t in IRR:
        m[f"acc_{t}_ic"] = float(am[:, K2, S[t], G1].mean())
        m[f"acc_{t}_df"] = float(am[:, K0, S[t], G1].mean())
    m["RetL_g"] = [float(np.mean([pc[:, K2, S[t], gi].mean() for t in LURE])) for gi in range(len(GAPS))]
    m["Pupd_g"] = [float(pn[:, K2, S["update"], gi].mean()) for gi in range(len(GAPS))]
    for t in IRR + ("update",):
        m[f"D_{t}_ic"] = float(dh[:, K2, S[t], G1].mean())
        m[f"Dlayer_{t}_ic"] = d["dh_layer"][:, K2, S[t], G1].mean(0).tolist()
    m["att_slot_base_ic"] = float(d["att_slot"][:, K2, S["baseline"], G1].mean())
    m["att_self_base_ic"] = float(d["att_self"][:, K2, S["baseline"], G1].mean())
    m["att_slot_upd_ic"] = float(d["att_slot"][:, K2, S["update"], G1].mean())
    m["att_slot_lure_ic"] = float(np.mean([d["att_slot"][:, K2, S[t], G1].mean() for t in LURE]))
    m["cint_base_ic"] = float(ci[:, K2, S["baseline"], G1].mean())
    m["SCI_v3_ic"] = float(m["cint_base_ic"] / (np.mean([m[f"S_{t}_ic"] for t in IRR]) + 1e-6))
    m["cint_by_k"] = [float(ci[:, k, S["baseline"], G1].mean()) for k in range(4)]
    m["SCI_v3_by_k"] = [float(ci[:, k, S["baseline"], G1].mean() /
                              (np.mean([kl[:, k, S[t], G1].mean() for t in IRR]) + 1e-6)) for k in range(4)]
    m["cand_mass_base_ic"] = float(d["cand_mass"][:, K2, S["baseline"], G1].mean())
    return m


def wil(x, alt):
    x = np.asarray(x, float)
    return float(stats.wilcoxon(x, alternative=alt).pvalue)


def perm_spearman(x, y, alt, n=100_000, seed=12345):
    rng = np.random.default_rng(seed)
    obs = spearman(x, y)
    y = np.asarray(y)
    null = np.array([spearman(x, rng.permutation(y)) for _ in range(n)])
    p = (np.sum(null >= obs) + 1) / (n + 1) if alt == "greater" else (np.sum(null <= obs) + 1) / (n + 1)
    return obs, float(p)


def holm(ps):
    names = list(ps)
    order = sorted(names, key=lambda k: ps[k])
    m = len(order); adj = {}; run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        adj[k] = run
    return adj


def main():
    out = sys.argv[1]
    M = [per_model(np.load(f)) for f in sys.argv[2:]]
    rho = [m["rho"] for m in M]
    col = lambda k: np.array([m[k] for m in M])
    raw, stat = {}, {}
    raw["H1a"] = wil(col("r_h") - col("r_c"), "greater")
    stat["H1a"] = {"median_r_h": float(np.median(col("r_h"))), "median_r_c": float(np.median(col("r_c")))}
    raw["H1b"] = wil(col("r_cint_trait"), "less")
    stat["H1b"] = {"median_r": float(np.median(col("r_cint_trait"))),
                   "p_two_sided": wil(col("r_cint_trait"), "two-sided")}
    for t in IRR:
        raw[f"H2-{t}"] = wil(col(f"logQ_{t}_ic"), "greater")
        stat[f"H2-{t}"] = {"median_Q": float(np.exp(np.median(col(f"logQ_{t}_ic"))))}
    raw["H3a"] = wil(col("slope_RetL_k"), "greater")
    stat["H3a"] = {"median_slope": float(np.median(col("slope_RetL_k"))), "p_two_sided": wil(col("slope_RetL_k"), "two-sided")}
    raw["H3b"] = wil(col("slope_P_k"), "less")
    stat["H3b"] = {"median_slope": float(np.median(col("slope_P_k"))), "p_two_sided": wil(col("slope_P_k"), "two-sided")}
    r, p = perm_spearman(rho, col("RetL_df"), "greater"); raw["H4a"] = p; stat["H4a"] = {"spearman": r}
    r, p = perm_spearman(rho, col("P_df"), "less"); raw["H4b"] = p; stat["H4b"] = {"spearman": r}
    raw["H5a"] = wil(col("slope_DL_g"), "less")
    stat["H5a"] = {"median_slope": float(np.median(col("slope_DL_g")))}
    raw["H5b"] = wil(col("r_irr") - col("r_rel"), "less")
    stat["H5b"] = {"median_r_irr": float(np.median(col("r_irr"))), "median_r_rel": float(np.median(col("r_rel")))}
    adj = holm(raw)
    verdict = {}
    for h in raw:
        ok = adj[h] < 0.05
        if h == "H1a":
            ok = ok and stat[h]["median_r_h"] >= 0.3
        verdict[h] = "PASS" if ok else "FAIL"
    res = {"n_models": len(M), "raw_p": raw, "holm_p": adj, "stats": stat, "verdict": verdict,
           "models": M}
    json.dump(res, open(out, "w"), indent=1)
    for h in raw:
        print(f"{h:12s} raw p={raw[h]:.2e} holm p={adj[h]:.2e} {verdict[h]}  {stat[h]}")


if __name__ == "__main__":
    main()
