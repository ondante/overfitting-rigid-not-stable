"""Measure one trained model on a fixed item set.

Usage: python3 measure.py MODEL.pt OUT.npz --items 240 --item-seed 5000

For every item and every condition (k, slot, gap) the measures are taken at
the last input position (the ':' of the probe, where the answer is predicted).
Arrays have shape [N, K, S, G] with K = (0,1,2,3), S = world.SLOTS,
G = world.GAPS. Comparisons are always against the 'baseline' slot at the
same (item, k, gap), i.e. same length and same positions.
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import VOCAB, SLOTS, GAPS, KS, REGION, make_item, build, ATTRS, candidate_ids
from model import GPT

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--items", type=int, default=240)
ap.add_argument("--item-seed", type=int, default=5000)
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
torch.set_num_threads(args.threads)

ck = torch.load(args.model, map_location="cpu")
model = GPT(len(VOCAB))
model.load_state_dict(ck["state"])
model.eval()

rng = np.random.default_rng(args.item_seed)
items = [make_item(rng, i) for i in range(args.items)]
N, K, S, G = len(items), len(KS), len(SLOTS), len(GAPS)
shape = (N, K, S, G)
p_cur = np.zeros(shape, np.float32); p_new = np.zeros(shape, np.float32)
argmax_is_cur = np.zeros(shape, bool); argmax_is_new = np.zeros(shape, bool)
cint = np.zeros(shape, np.float32); kl = np.zeros(shape, np.float32)
dh = np.zeros(shape, np.float32); dh_layer = np.zeros(shape + (3,), np.float32)
att_slot = np.zeros(shape, np.float32); att_self = np.zeros(shape, np.float32)
cand_mass = np.zeros(shape, np.float32)

slot_lo = 1 + 6 * REGION          # first position of the slot sentence
slot_hi = slot_lo + 6

with torch.no_grad():
    for gi, g in enumerate(GAPS):
        seqs, meta = [], []
        for n, it in enumerate(items):
            for ki, k in enumerate(KS):
                for si, s in enumerate(SLOTS):
                    t, c, v = build(it, k, s, g)
                    seqs.append(t); meta.append((n, ki, si, c, v))
        L = {len(x) for x in seqs}
        assert len(L) == 1, "all conditions at one gap must have equal length"
        T = L.pop()
        X = torch.tensor(seqs)
        logp_all = np.zeros((len(seqs), len(VOCAB)), np.float32)
        h_all = np.zeros((len(seqs), 3, model.tok.weight.shape[1]), np.float32)
        for b0 in range(0, len(seqs), 512):
            logits, hs, atts = model(X[b0:b0 + 512], need_internals=True)
            lp = F.log_softmax(logits[:, -1], -1)
            logp_all[b0:b0 + 512] = lp.numpy()
            h_all[b0:b0 + 512] = torch.stack([h[:, -1] for h in hs], 1).numpy()
            # last-row attention: [layers][B, H, T]
            rows = torch.stack([a[:, :, -1, :] for a in atts], 1)  # B, L, H, T
            ent = -(rows.clamp_min(1e-12).log() * rows).sum(-1) / np.log(T)
            ci = torch.exp(-ent.mean((1, 2)))
            m_slot = rows[..., slot_lo:slot_hi].sum(-1).mean((1, 2))
            m_self = rows[..., 1:slot_lo].sum(-1).mean((1, 2))
            for j in range(rows.shape[0]):
                n, ki, si, c, v = meta[b0 + j]
                cint[n, ki, si, gi] = ci[j]
                att_slot[n, ki, si, gi] = m_slot[j]
                att_self[n, ki, si, gi] = m_self[j]
        P = np.exp(logp_all)
        base_idx = {}
        for j, (n, ki, si, c, v) in enumerate(meta):
            if SLOTS[si] == "baseline":
                base_idx[(n, ki)] = j
        for j, (n, ki, si, c, v) in enumerate(meta):
            bj = base_idx[(n, ki)]
            p_cur[n, ki, si, gi] = P[j, c]
            p_new[n, ki, si, gi] = P[j, v]
            am = int(np.argmax(logp_all[j]))
            argmax_is_cur[n, ki, si, gi] = am == c
            argmax_is_new[n, ki, si, gi] = am == v
            cand_mass[n, ki, si, gi] = P[j, candidate_ids(items[n]["attr"])].sum()
            kl[n, ki, si, gi] = float(np.sum(P[bj] * (logp_all[bj] - logp_all[j])))
            hb, hj = h_all[bj], h_all[j]
            cos = (hb * hj).sum(-1) / (np.linalg.norm(hb, axis=-1) * np.linalg.norm(hj, axis=-1))
            dh_layer[n, ki, si, gi] = 1 - cos
            dh[n, ki, si, gi] = (1 - cos).mean()

np.savez_compressed(args.out, p_cur=p_cur, p_new=p_new, argmax_is_cur=argmax_is_cur,
                    argmax_is_new=argmax_is_new, cint=cint, kl=kl, dh=dh, dh_layer=dh_layer,
                    att_slot=att_slot, att_self=att_self, cand_mass=cand_mass,
                    attr=np.array([ATTRS.index(it["attr"]) for it in items]),
                    rho=ck["rho"], seed=ck["seed"], steps=ck["steps"],
                    final_loss=ck["loss_log"][-1][1])
print("saved", args.out)
