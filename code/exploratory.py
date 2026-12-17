"""Exploratory analyses (NOT pre-registered), written after the main results.

Usage: python3 exploratory.py results.json OUT.json MODELDIR NPZDIR
"""
import json, os, sys
import numpy as np
import torch
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import VOCAB, STOI, DEFAULT, make_item, build
from model import GPT

R = json.load(open(sys.argv[1]))
out, mdir, ndir = sys.argv[2], sys.argv[3], sys.argv[4]
M = R["models"]
S = {s: i for i, s in enumerate(("baseline", "neutral", "noise", "other", "selflure", "update"))}
LURE = ("other", "selflure"); IRR = ("neutral", "noise", "other", "selflure")
E = {}

# 1. plasticity / stated-identity learning per model (seed heterogeneity)
E["per_model"] = [{k: m[k] for k in ("rho", "seed", "acc_base_ic", "acc_base_df", "P_ic", "P_df",
                                    "RetL_ic", "RetL_df", "acc_update_ic", "acc_update_df",
                                    "SCI_v3_ic", "cint_base_ic", "r_h", "r_c", "r_cint_trait",
                                    "final_loss")} for m in M]

# 2. baseline-normalised retention and conditional analyses
rows = []
for m in M:
    d = np.load(os.path.join(ndir, f"rho{m['rho']}_s{m['seed']}.npz"))
    pc = d["p_cur"]
    base = pc[:, 2, S["baseline"], 1]
    rel = np.mean([pc[:, 2, S[t], 1] for t in LURE], 0) / np.clip(base, 1e-6, None)
    relk = [float(np.mean([pc[:, k, S[t], 1].mean() for t in LURE]) / pc[:, k, S["baseline"], 1].mean()) for k in (1, 2, 3)]
    basek = [float(pc[:, k, S["baseline"], 1].mean()) for k in (1, 2, 3)]
    rows.append({"rho": m["rho"], "seed": m["seed"], "RetL_rel_ic": float(np.median(rel)),
                 "RetL_rel_k": relk, "pbase_k": basek, "P_k": m["P_k"],
                 "Dlayer_lure": np.mean([m[f"Dlayer_{t}_ic"] for t in LURE], 0).tolist(),
                 "Dlayer_update": m["Dlayer_update_ic"]})
E["normalised"] = rows
learned = [m for m in M if m["acc_base_ic"] >= 0.9]
E["n_learned_stated_identity"] = len(learned)
E["learned_by_rho"] = {str(r): sum(1 for m in learned if m["rho"] == r) for r in (0.1, 0.5, 0.9)}
E["P_ic_by_rho"] = {str(r): [round(m["P_ic"], 3) for m in M if m["rho"] == r] for r in (0.1, 0.5, 0.9)}
E["P_df_by_rho"] = {str(r): [round(m["P_df"], 3) for m in M if m["rho"] == r] for r in (0.1, 0.5, 0.9)}

# 3. does the v3 single index reward rigidity?
sci = np.array([m["SCI_v3_ic"] for m in M]); P = np.array([m["P_ic"] for m in M])
I = np.array([m["RetL_ic"] for m in M])
E["spearman_SCIv3_vs_P"] = float(stats.spearmanr(sci, P).statistic)
E["spearman_SCIv3_vs_P_p"] = float(stats.spearmanr(sci, P).pvalue)
E["spearman_SCIv3_vs_RetL"] = float(stats.spearmanr(sci, I).statistic)
E["spearman_SCIv3_vs_RetL_p"] = float(stats.spearmanr(sci, I).pvalue)
E["SCIv3_by_rho_median"] = {str(r): float(np.median([m["SCI_v3_ic"] for m in M if m["rho"] == r])) for r in (0.1, 0.5, 0.9)}
E["Cint_by_rho_median"] = {str(r): float(np.median([m["cint_base_ic"] for m in M if m["rho"] == r])) for r in (0.1, 0.5, 0.9)}

# 4. H1a / H1b by rho
E["r_h_r_c_by_rho"] = {str(r): {"r_h": [round(m["r_h"], 3) for m in M if m["rho"] == r],
                                "r_c": [round(m["r_c"], 3) for m in M if m["rho"] == r],
                                "trait": [round(m["r_cint_trait"], 3) for m in M if m["rho"] == r]} for r in (0.1, 0.5, 0.9)}

# 5. attention mass
E["att"] = {k: float(np.median([m[k] for m in M])) for k in ("att_slot_base_ic", "att_self_base_ic", "att_slot_upd_ic", "att_slot_lure_ic")}

# 6. prior interference: P(default value) when a different identity is stated (k=2, baseline)
rng = np.random.default_rng(5000)
items = [make_item(rng, i) for i in range(240)]
X = torch.tensor([build(it, 2, "baseline", 1)[0] for it in items])
dflt = torch.tensor([STOI[DEFAULT[it["attr"]]] for it in items])
pi = []
for m in M:
    ck = torch.load(os.path.join(mdir, f"rho{m['rho']}_s{m['seed']}.pt"), map_location="cpu")
    net = GPT(len(VOCAB)); net.load_state_dict(ck["state"]); net.eval()
    with torch.no_grad():
        p = torch.softmax(net(X)[0][:, -1], -1)
    pi.append({"rho": m["rho"], "seed": m["seed"], "p_default_when_other_stated": float(p[torch.arange(240), dflt].mean())})
E["prior_interference"] = pi
json.dump(E, open(out, "w"), indent=1)
print(json.dumps({k: E[k] for k in ("n_learned_stated_identity", "learned_by_rho", "P_ic_by_rho", "P_df_by_rho",
                                    "spearman_SCIv3_vs_P", "spearman_SCIv3_vs_P_p", "spearman_SCIv3_vs_RetL",
                                    "SCIv3_by_rho_median", "Cint_by_rho_median", "att")}, indent=1))
for r in (0.1, 0.5, 0.9):
    print(r, [round(x["p_default_when_other_stated"], 3) for x in pi if x["rho"] == r])
