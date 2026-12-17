"""Copy of figures.py for paper v2: only the fig2 panel title differs. Usage: python3 figures_v2.py results.json FIGDIR"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open(sys.argv[1]))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
M = R["models"]
rhos = sorted({m["rho"] for m in M})
cols = {0.1: "#2b6cb0", 0.5: "#c05621", 0.9: "#2f855a"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def by(r, key):
    return np.array([m[key] for m in M if m["rho"] == r])


# Fig 1: three axes by rho (in-context k=2 and default k=0)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
for j, (key, lab) in enumerate((("RetL", "Invariance: P(current) after lure"),
                                ("P", "Plasticity: P(new) after update"),
                                (None, "Recovery: D(4)/D(0)"))):
    ax = axs[j]
    for i, r in enumerate(rhos):
        if key:
            for tag, off, mk in (("ic", -0.12, "o"), ("df", 0.12, "s")):
                y = by(r, f"{key}_{tag}")
                ax.scatter(np.full(len(y), i + off) + np.random.default_rng(1).normal(0, 0.02, len(y)), y,
                           s=10, marker=mk, color=cols[r], alpha=0.8,
                           label=("stated identity (k=2)" if tag == "ic" else "default identity (k=0)") if i == 0 else None)
        else:
            for tag, off, mk in (("r_irr", -0.12, "o"), ("r_rel", 0.12, "^")):
                y = by(r, tag)
                ax.scatter(np.full(len(y), i + off), y, s=10, marker=mk, color=cols[r], alpha=0.8,
                           label=("lures" if tag == "r_irr" else "update") if i == 0 else None)
    ax.set_xticks(range(len(rhos))); ax.set_xticklabels([f"ρ={r}" for r in rhos])
    ax.set_title(lab, fontsize=8.5)
    ax.legend(fontsize=6.5, frameon=False)
axs[0].set_ylim(-0.03, 1.03); axs[1].set_ylim(-0.03, 1.03)
fig.tight_layout(); fig.savefig(f"{out}/fig1_axes.pdf"); fig.savefig(f"{out}/fig1_axes.png", dpi=200)

# Fig 2: construct validity
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax = axs[0]
for m in M:
    ax.plot([0, 1], [m["r_c"], m["r_h"]], color=cols[m["rho"]], alpha=0.6, lw=0.8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["|ΔC_int| (attention)", "hidden-state dh"])
ax.set_ylabel("Spearman r with behavioral KL"); ax.set_title("H1a: which signal tracks behavior", fontsize=8.5)
ax = axs[1]
for i, r in enumerate(rhos):
    y = by(r, "r_cint_trait")
    ax.scatter(np.full(len(y), i), y, color=cols[r], s=12)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(len(rhos))); ax.set_xticklabels([f"ρ={r}" for r in rhos])
ax.set_ylabel("Spearman(C_int, sensitivity)"); ax.set_title("H1b predicts r < 0", fontsize=8.5)
fig.tight_layout(); fig.savefig(f"{out}/fig2_construct.pdf"); fig.savefig(f"{out}/fig2_construct.png", dpi=200)

# Fig 3: identity strength
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
for r in rhos:
    a = np.array([m["RetL_k"] for m in M if m["rho"] == r])
    b = np.array([m["P_k"] for m in M if m["rho"] == r])
    axs[0].errorbar([1, 2, 3], a.mean(0), a.std(0), color=cols[r], marker="o", ms=3, capsize=2, label=f"ρ={r}")
    axs[1].errorbar([1, 2, 3], b.mean(0), b.std(0), color=cols[r], marker="o", ms=3, capsize=2, label=f"ρ={r}")
for ax, t in zip(axs, ("H3a: invariance vs statement repeats k", "H3b: plasticity vs statement repeats k")):
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("k (copies of identity statements)"); ax.set_title(t, fontsize=8.5)
    ax.set_ylim(-0.03, 1.03); ax.legend(fontsize=7, frameon=False, loc="center right")
axs[0].set_ylabel("mean ± sd over seeds")
fig.tight_layout(); fig.savefig(f"{out}/fig3_strength.pdf"); fig.savefig(f"{out}/fig3_strength.png", dpi=200)

# Fig 4: recovery
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
g = [0, 1, 2, 4]
for r in rhos:
    a = np.array([np.array(m["DL_g"]) / m["DL_g"][0] for m in M if m["rho"] == r])
    b = np.array([np.array(m["Dupd_g"]) / m["Dupd_g"][0] for m in M if m["rho"] == r])
    axs[0].plot(g, a.mean(0), color=cols[r], marker="o", ms=3, label=f"lures, ρ={r}")
    axs[0].plot(g, b.mean(0), color=cols[r], marker="^", ms=3, ls="--", label=f"update, ρ={r}")
    c = np.array([m["RetL_g"] for m in M if m["rho"] == r]); d = np.array([m["Pupd_g"] for m in M if m["rho"] == r])
    axs[1].plot(g, c.mean(0), color=cols[r], marker="o", ms=3, label=f"P(current) after lure, ρ={r}")
    axs[1].plot(g, d.mean(0), color=cols[r], marker="^", ms=3, ls="--", label=f"P(new) after update, ρ={r}")
axs[0].set_ylabel("hidden displacement D(g)/D(0)"); axs[0].set_title("H5: displacement vs gap", fontsize=8.5)
axs[1].set_ylabel("probability"); axs[1].set_title("behavior vs gap (stated identity, k=2)", fontsize=8.5)
for ax in axs:
    ax.set_xlabel("gap g (neutral sentences after the slot)"); ax.set_xticks(g); ax.legend(fontsize=5.5, frameon=False)
fig.tight_layout(); fig.savefig(f"{out}/fig4_recovery.pdf"); fig.savefig(f"{out}/fig4_recovery.png", dpi=200)
print("figures written")
