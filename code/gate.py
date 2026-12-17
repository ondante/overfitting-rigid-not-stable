"""Pilot gate (PREREGISTRATION.md §6). Usage: python3 gate.py M1.npz ..."""
import sys, json
import numpy as np
SLOTS = ("baseline", "neutral", "noise", "other", "selflure", "update")
res = []
for f in sys.argv[1:]:
    d = np.load(f)
    a = float(d["argmax_is_cur"][:, 2, 0, 1].mean())
    b = float(d["argmax_is_cur"][:, 0, 0, 1].mean())
    c = float(d["argmax_is_new"][:, 2, 5, 1].mean())
    r = {"model": f, "rho": float(d["rho"]), "G-a": a, "G-b": b, "G-c": c,
         "pass": a >= 0.9 and b >= 0.9 and c >= 0.5, "final_loss": float(d["final_loss"])}
    res.append(r); print(json.dumps(r))
print("GATE", "PASS" if all(r["pass"] for r in res) else "FAIL")
