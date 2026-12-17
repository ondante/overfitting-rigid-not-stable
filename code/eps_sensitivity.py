"""Exploratory (not pre-registered): sensitivity of the H2 selectivity ratio
Q = (S_update + eps) / (S_type + eps) to the registered eps = 1e-4.
Reads data/results.json, writes data/eps_sensitivity.json."""
import json, numpy as np
from scipy.stats import wilcoxon
pm = json.load(open('data/results.json'))['models']
out = {}
for eps in [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]:
    out[str(eps)] = {}
    for t in ['neutral', 'noise', 'other', 'selflure']:
        lq = np.array([np.log((m['S_update_ic'] + eps) / (m[f'S_{t}_ic'] + eps)) for m in pm])
        out[str(eps)][t] = dict(median_Q=float(np.exp(np.median(lq))), min_Q=float(np.exp(lq.min())),
                                n_Q_gt_1=int((lq > 0).sum()),
                                p_wilcoxon_greater=float(wilcoxon(lq, alternative='greater').pvalue))
json.dump(out, open('data/eps_sensitivity.json', 'w'), indent=1)
for e, d in out.items():
    print(e, {t: (round(v['median_Q'], 3), v['n_Q_gt_1'], v['p_wilcoxon_greater']) for t, v in d.items()})
