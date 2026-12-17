# Overfitting Makes Small Transformers Rigid, Not Stable — supplement

Jiho Park, December 2026. Code under MIT; text and data under CC BY 4.0.

## Contents
- `PREREGISTRATION.md` — hypotheses, measures, tests and pilot gate, written before any main-run model was trained; §9 records the frozen design after the gate.
- `data/sha256_draft.txt`, `data/sha256_frozen.txt` — SHA-256 checksums of the pre-registration and code at the two freeze points.
- `code/world.py` — the synthetic Narrator World language, training documents and test items.
- `code/model.py` — the 3-layer transformer exposing attention weights and hidden states.
- `code/train.py` — training (one model per call).
- `code/measure.py` — measures every test condition for one model (per-item arrays).
- `code/analyze.py` — the registered analysis (12 tests, Holm).
- `code/gate.py` — the pilot gate. `code/run_main.sh` — the main run. `code/figures.py` — figures.
- `code/exploratory.py` — analyses added after the results (not registered; labelled as exploratory in the paper).
- `data/pilot/` — pilot gate results. `data/main/*.npz` — per-model, per-item measurements (24 models). `data/results.json` — all per-model summaries and test results.
- `models/main/*.pt` — the 24 trained models (state dicts).

## Reproduce
Python 3, numpy, scipy, matplotlib, torch (CPU).
```
sh code/run_main.sh                      # trains and measures 24 models (about 1.5 h on 4 CPU cores)
python3 code/analyze.py data/results.json data/main/*.npz
python3 code/figures.py data/results.json figures
```
Seeds: pilot 901–906 (items 4000), main ρ = 0.1: 1001–1008, ρ = 0.5: 2001–2008, ρ = 0.9: 3001–3008 (items 5000).

## Deviations and notes
- Main run used 6000 training steps (the pre-registered fallback after the 3000-step pilot failed the gate). The rho = 0.9 regime failed the gate at 6000 steps as well; it was run and reported as registered.
- After the freeze, only the legend position of figures/fig3_strength was changed (cosmetic). No analysis code was changed.
- code/exploratory.py, data/exploratory.json, code/eps_sensitivity.py and data/eps_sensitivity.json are not pre-registered. The eps check (2026-12-17) recomputes the H2 ratio for eps 1e-8 to 1e-1; the verdict is unchanged.
- The paper is paper/asc2.tex (asc_v2.pdf). Its figures are in figures/v2, made by code/figures_v2.py, a copy of the frozen figures.py that differs only in one panel title.
- PREREGISTRATION.md and the frozen code are kept exactly as hashed. They describe the motivation as written before the study, which refers to an earlier protocol paper by the author; the paper itself reports only this study.
