"""Train one model. Usage: python3 train.py --rho 0.5 --seed 1001 --steps 3000 --out path.pt"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import VOCAB, train_batch
from model import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--rho", type=float, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--out", required=True)
args = ap.parse_args()

torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
T = 96
model = GPT(len(VOCAB), ctx=T)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01, betas=(0.9, 0.98))
warm, lr_max, lr_min = 200, 3e-3, 3e-4
t0 = time.time()
log = []
for step in range(args.steps):
    lr = lr_max * (step + 1) / warm if step < warm else \
        lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm)))
    for gpar in opt.param_groups:
        gpar["lr"] = lr
    xb = torch.from_numpy(train_batch(rng, args.rho, args.batch, T))
    logits, _, _ = model(xb[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), xb[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 250 == 0 or step == args.steps - 1:
        log.append((step, loss.item()))
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.save({"state": model.state_dict(), "rho": args.rho, "seed": args.seed,
            "steps": args.steps, "loss_log": log, "seconds": time.time() - t0,
            "n_params": sum(p.numel() for p in model.parameters())},
           args.out)
print(json.dumps({"rho": args.rho, "seed": args.seed, "final_loss": log[-1][1],
                  "seconds": round(time.time() - t0, 1)}))
