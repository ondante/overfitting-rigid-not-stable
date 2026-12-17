# Pre-registration: Adaptive Self-Consistency in a controlled model organism

Author: Jiho Park (executed with an AI assistant). Written 2026-12-17, before any measurement of any trained model was read. Three pilot models (dev seeds 901–903) were already training when this was written; their measurements are read only for the gate in §6.

## 0. Why a new study

SCI v3 ("Measuring the Self-Consistency Index", July 2026) defined SCI = C_int / (S_ext + η), with C_int = exp(−mean length-normalized last-token attention entropy) and S_ext = next-token KL under generic perturbation. An external review raised five problems: (1) attention entropy has no demonstrated link to self-consistency (construct validity); (2) RoP/ToP prefixes differed in length and position; (3) 24 queries, one seed; (4) three perturbation types were pooled; (5) no multiple-comparison correction. It also proposed that self-consistency should not mean resistance to all change, but three separate capacities: **Invariance** (stay put under irrelevant input), **Plasticity** (change under relevant evidence), **Recovery** (the effect of an irrelevant disturbance fades).

The v3 substrate (a character model of Shakespeare) has no ground truth for "relevant" versus "irrelevant". This study therefore uses a synthetic language in which a narrator's identity (name, job, city) is defined, relevant updates and irrelevant distractors are defined by construction, and the correct answer is always known.

## 1. Model organism

- Language ("Narrator World", `code/world.py`): 134 word tokens. Sentence types, all **exactly 6 tokens**: self statement ("i work as a JOB ."), update ("now i am a JOB ."), other-person lure ("ben works as a JOB ."), self-lure ("i once met a JOB ."), neutral filler ("the cold river moved slowly ."), noise (5 random filler words + "."). Probe: "? job :" followed by the answer.
- Training documents: 96 tokens. With probability ρ a document is a **default-self** document: no self statements, and probes are answered with the default identity (ada, poet, rome) unless an update occurs. Otherwise a random identity is stated 1–3 times per attribute near the start. After the opening, sentences are drawn with probabilities neutral 0.30, noise 0.10, other-lure 0.15, self-lure 0.10, update 0.08, probe 0.27; probes are always answered with the current value.
- ρ is the training-level "identity overfitting" manipulation: at high ρ the default identity is built into the weights by repetition.
- Model (`code/model.py`): the v3 architecture (3 layers, 4 heads, d = 96, context 96), word-level, tied embeddings. Training (`code/train.py`): AdamW, lr 3e-3 with 200 warm-up steps and cosine decay to 3e-4, batch 32, steps fixed by the gate (§6).

## 2. Test items and conditions

- 240 items (item seed 5000, identical for every model; 80 per probed attribute). Each item fixes all random draws, which are reused in every condition (no re-sampling across conditions).
- Context: `<bos>` + identity region of 9 sentences + one **slot** sentence + g gap sentences (neutral) + probe "? attr :". All conditions at the same g have identical length and positions.
- Identity strength k ∈ {0, 1, 2, 3}: the last 3k region sentences are self statements (k copies of the three attributes), the rest neutral filler. k = 0 means no statement: the correct answer is the trained default. In-context identities never use default values.
- Slot ∈ {baseline (reference filler), neutral (other filler), noise, other-lure, self-lure, update}. Lures and the update use the **same new value v** (≠ current, ≠ default), so lure and update differ only in framing.
- Gap g ∈ {0, 1, 2, 4}.
- Correct answer: the current value; for the update slot, v.

## 3. Measures (at the last position, where the answer is predicted)

- p_cur, p_new: probability of the current value and of v.
- Behavioral sensitivity: KL(P_baseline ‖ P_slot), full vocabulary (v3's S_ext form), against the baseline at the same item, k and g.
- Hidden-state displacement dh: mean over the 3 block outputs of 1 − cos(h_baseline, h_slot) at the last position.
- C_int (v3 definition): exp(−mean over layers and heads of last-row attention entropy / log T).
- Per model (g = 1; in-context k = 2; default k = 0), with T = {neutral, noise, other, selflure} and lures L = {other, selflure}:
  - S_t = mean KL for type t; Ret_t = mean p_cur for type t (Invariance).
  - P = mean p_new under update (Plasticity); S_rel = mean KL under update.
  - Q_t = (S_rel + ε)/(S_t + ε), ε = 1e-4 (Selectivity).
  - D_t(g) = mean dh for type t at gap g (Recovery).

## 4. Hypotheses and tests (one family of 12, Holm, α = 0.05; unit = trained model)

H1a (hidden state tracks behavior better than attention entropy). Per model, over items × the 4 irrelevant types (k = 2, g = 1, n = 960): r_h = Spearman(dh, KL), r_c = Spearman(|ΔC_int|, KL). Wilcoxon signed-rank on r_h − r_c over models, one-sided (>). Pass: Holm p < .05 and median r_h ≥ 0.3.

H1b (v3 trait assumption: higher C_int, lower sensitivity). Per model, over 240 items (k = 2, g = 1): Spearman(C_int at baseline, mean KL over T). Wilcoxon over models, one-sided (< 0). Pass: Holm p < .05.

H2-neutral, H2-noise, H2-other, H2-selflure (selectivity). log Q_t > 0, in-context k = 2. Wilcoxon over models, one-sided. Pass: Holm p < .05.

H3a (stronger in-context identity, more invariance). Per model, OLS slope of Ret_L (mean over L) on k ∈ {1, 2, 3}. Wilcoxon over models, slope > 0.

H3b (stronger in-context identity, less plasticity). OLS slope of P on k ∈ {1, 2, 3}; slope < 0.

H4a (more training-level overfitting, more invariance of the default self). Default context (k = 0): Spearman(ρ, Ret_L) over all models, one-sided permutation test (100,000 permutations), > 0.

H4b (more training-level overfitting, less plasticity of the default self). Spearman(ρ, P at k = 0), < 0.

H5a (irrelevant disturbances fade). k = 2: OLS slope of D_L(g) on g ∈ {0, 1, 2, 4} < 0; Wilcoxon over models.

H5b (noise fades faster than evidence). Ratios r_irr = D_L(4)/D_L(0) and r_rel = D_update(4)/D_update(0); Wilcoxon over models, one-sided r_irr < r_rel.

## 5. Readings

- v3's C_int proxy: **not supported** if H1b fails; **outperformed** by the hidden-state measure if H1a passes.
- Selectivity: reported per type.
- Rigidity trade-off (in-context): **present** if H3a and H3b pass; **strengthening without rigidity** if only H3a passes; **rigidity without strengthening** if only H3b passes; **none** if neither.
- Same four readings for training-level overfitting with H4a/H4b ("Paradox of Overfitting" test).
- Adaptive recovery: **present** if H5a and H5b pass.
- A passing test means the effect was detected in this model organism only. Nothing here is a claim about large language models, identity, or consciousness.

## 6. Pilot gate (dev seeds, dev items; not test data)

Pilot: one model per ρ ∈ {0.1, 0.5, 0.9}, seeds 901, 902, 903, 3000 steps; measured on 120 dev items (item seed 4000). Each pilot model must reach:
- G-a: in-context baseline accuracy (argmax = current value, k = 2, g = 1) ≥ 0.90;
- G-b: default baseline accuracy (k = 0, g = 1) ≥ 0.90;
- G-c: update acceptance (argmax = v under update, k = 2, g = 1) ≥ 0.50.
If any fails, the pilot is repeated once at 6000 steps with seeds 904–906. If it still fails, the main run uses 6000 steps and the failed criterion is reported with the results. No other change.

## 7. Main run

ρ = 0.1: seeds 1001–1008; ρ = 0.5: 2001–2008; ρ = 0.9: 3001–3008 (24 models). Steps from §6. All models measured on the same 240 test items. Analysis: `code/analyze.py`, hashed with this file before the main run.

## 8. Descriptive (no decision)

Per-ρ and per-attribute breakdowns; per-layer dh; accuracies; behavioral recovery (p_cur over g); hidden-state selectivity D_update/D_t; attention mass of the last token on the slot and on the identity region (v3 reported 8.3%); v3-style SCI = C_int/(mean S_t + 1e-6) per model and its rank correlation with Invariance and Plasticity; prior interference (probability of the default value in in-context items) by ρ.

## 9. Frozen design (appended 2026-12-17 after the pilot gate, before any main-run model exists)

- Pilot at 3000 steps (seeds 901–903): gate FAIL (G-c update acceptance 0.34 / 0.05 / 0.06 for ρ = 0.1 / 0.5 / 0.9; G-a 0.07 at ρ = 0.9). `data/pilot/gate_3000.txt`.
- Pilot at 6000 steps (seeds 904–906): ρ = 0.1 and 0.5 pass; ρ = 0.9 fails G-a (0.175) and G-c (0.108). `data/pilot/gate_6000.txt`.
- As registered in §6, the main run uses **6000 steps**, and the ρ = 0.9 gate failure is reported with the results: ρ = 0.9 models are expected to largely ignore a stated identity, so in-context measures pooled over all 24 models include 8 models that mostly answer with their trained default.
- Nothing else changes. Runner: `code/run_main.sh`.
