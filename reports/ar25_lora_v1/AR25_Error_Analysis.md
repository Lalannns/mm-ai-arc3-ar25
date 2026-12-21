# AR25 LoRA v1 — Evaluation & Error Analysis

**Model:** `LiquidAI/LFM3-VL-2B-MLX-4bit` (base) vs. base + LoRA adapter `adapters/ar25_lora_v1/`
**Task:** given an initial and a final 64×64 AR25 grid image, report the number of changed cells and every directed color transition with its cell count.
**Test set:** 17 held-out ordered image pairs (`data/finetuning_ar25_v1/test.jsonl`).
**Sources:** `base_predictions.jsonl`, `finetuned_predictions.jsonl`, `evaluation_summary.json`, `evaluation_comparison.csv`.
**Derived metrics:** `error_analysis_metrics.json`, produced by `python scripts/analyze_ar25_lora_errors.py`. That script only reads the saved predictions. It does not run, retrain or rescore the models, and the original result files were left as they were.

---

## 1. Summary

| | Base | Fine-tuned (LoRA v1) |
|---|---:|---:|
| Parseable answers | 0 / 17 (0%) | **17 / 17 (100%)** |
| Exact changed-cell count | 0 / 17 | 1 / 17 (5.9%) |
| Exact transition map | 1 / 17* | 1 / 17 (5.9%) |
| Exact count on samples with ≥1 changed cell | 0 / 16 | **0 / 16** |
| Mean time per answer | 9.1 s | 1.7 s |

\* See §5.1: the base model's single "exact" transition map is a scoring artifact.

**Conclusion.** The LoRA adapter taught the model the **answer format**: every response is parseable, short and template-conformant. It did **not** teach the model to **compare the two images**. The single correct fine-tuned answer is the one test pair with no change at all (gold = 0, predicted = 0). On all 16 pairs where something changed, the count is wrong, and it is always too low, typically by two orders of magnitude. The 94.7 % validation token accuracy measures how well the model reproduces the answer template token by token. It is not task accuracy and must not be reported as such.

---

## 2. Per-sample results

Gold = ground truth computed from the 64×64 arrays. "Types" = number of distinct directed transitions (from → to). "Types hit" = predicted transition types that also appear in gold.

| # | Gold cells | FT pred | Abs. error | Gold types | FT types | Types hit | Spurious types | FT count correct | FT map exact |
|--:|--:|--:|--:|--:|--:|--:|--:|:-:|:-:|
| 1 | 371 | 3 | 368 | 5 | 1 | 1 | 0 | ✗ | ✗ |
| 2 | 110 | **0** | 110 | 7 | 0 | 0 | 0 | ✗ | ✗ |
| 3 | 110 | 4 | 106 | 7 | 4 | 0 | 4 | ✗ | ✗ |
| 4 | 91 | 4 | 87 | 7 | 4 | 0 | 4 | ✗ | ✗ |
| 5 | 784 | 12 | 772 | 13 | 9 | 6 | 3 | ✗ | ✗ |
| 6 | 147 | **0** | 147 | 7 | 0 | 0 | 0 | ✗ | ✗ |
| 7 | 127 | 3 | 124 | 5 | 1 | 1 | 0 | ✗ | ✗ |
| 8 | 111 | 4 | 107 | 7 | 18 | 2 | 16 | ✗ | ✗ |
| 9 | 146 | **0** | 146 | 7 | 0 | 0 | 0 | ✗ | ✗ |
| 10 | 496 | 4 | 492 | 7 | 1 | 1 | 0 | ✗ | ✗ |
| 11 | 397 | 3 | 394 | 6 | 1 | 1 | 0 | ✗ | ✗ |
| 12 | 372 | 4 | 368 | 5 | 4 | 1 | 3 | ✗ | ✗ |
| 13 | 147 | **0** | 147 | 7 | 0 | 0 | 0 | ✗ | ✗ |
| 14 | 453 | 4 | 449 | 6 | 1 | 1 | 0 | ✗ | ✗ |
| 15 | 109 | **0** | 109 | 7 | 0 | 0 | 0 | ✗ | ✗ |
| 16 | 477 | 11 | 466 | 9 | 6 | 3 | 3 | ✗ | ✗ |
| 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | ✓ | ✓ |

The base model produced no parseable count for any sample (see §4).

---

## 3. Fine-tuned model: error categories

### 3.1 Systematic, severe undercounting (16 / 16 changed samples)

| Statistic (fine-tuned, n = 17) | Value |
|---|---:|
| Mean absolute count error | 258.4 cells |
| Median absolute count error | 147 cells |
| Undercounts on samples with changes | 16 / 16 |
| Overcounts | 0 / 16 |
| Median predicted ÷ gold (samples with changes) | 0.008 (≈ 1 %) |
| Largest prediction on the whole test set | 12 (gold for that sample: 784) |

Predicted values are confined to **{0, 3, 4, 11, 12}** (0 ×6, 3 ×3, 4 ×6, 11 ×1, 12 ×1), while gold counts on the test set range from 0 to 784 (median 147).

This is **not** imitation of the training label distribution: training labels have a median of 146 and a mean of 155.6, and only 2 of 81 training pairs have 0 changed cells. Predictions are far below anything the model was trained to output.

### 3.2 False "no change" answers (5 / 16 changed samples)

Samples 2, 6, 9, 13 and 15 answer `Changed cells: 0. No color transitions occurred.` even though 109–147 cells changed. These five pairs share the same transition pattern (`0↔9`, `4↔9`, `5↔9`, `11→5`). The model treats a pair that changed substantially as identical.

### 3.3 Only the small, salient change is detected

The most frequent gold transition that the model does report is **`11 → 5`** (blue → gray). In gold, it typically covers only 1–3 cells. It appears in 13/17 gold maps and in 8/17 fine-tuned maps. When the model reports anything correct, it is usually this one small object change. For example, sample 1: gold `11→5: 2`, predicted `11→5: 3`, and the model misses 369 other changed cells.

The large changes are missed almost entirely. These are background and region swaps: `9↔10` (168 cells each way), `0↔9`, `4↔9` and `5↔9`. They make up nearly all changed cells.

Transition-type detection across all 17 samples:

| | Value |
|---|---:|
| Gold transition types (total) | 112 |
| Predicted types that are in gold (TP) | 17 |
| Predicted types not in gold (FP) | 33 |
| Gold types missed (FN) | 95 |
| Type precision | 34.0 % |
| Type recall | 15.2 % |
| Shared types with an **exact** cell count | **0** |

Even when a transition type is right, its cell count is never exactly right.

### 3.4 Hallucinated transitions and colors

- Sample 3 predicts `11→12`, `11→13`, `12→11` and `12→13`. Color **13 never occurs** in any train, validation or test label. The label vocabulary is only {0, 4, 5, 9, 10, 11, 12}.
- Sample 8 predicts **18 transition types** (gold: 7), 16 of them spurious, and includes color 8, which also never occurs in any label.
- Color **names** are not consistent with color **indices**. In sample 8, 11 is called "black", 10 "yellow" and 4 "white". In sample 3, 12 is called "yellow". The labels always use 0 = black, 4 = yellow, 5 = gray, 9 = brown, 10 = white, 11 = blue and 12 = green. The model copies the template's shape without grounding it in the palette.

### 3.5 Degenerate repetition and internal inconsistency

- Sample 8 falls into a repetition loop. It lists the same transitions several times and runs until the 512-token limit cuts the response off mid-line. The parser keeps the last value per key, so the scored map is not well defined.
- The reported total equals the sum of the listed transitions in only **11 / 17** responses. For example, sample 8 reports "Changed cells: 4" while listing transitions that sum to more than 20. Each changed cell has exactly one transition, so the total must always equal that sum. The model has not learned this rule.

---

## 4. Base model: error categories

- **0 / 17 parseable.** All 17 base responses start a free-form chain of reasoning ("The user wants me to compare two grid images… Let me define coordinates…"). None contains `</think>` or a `Changed cells:` line before the 512-token generation limit.
- The base model also misreads the image structure. It describes the scenes as "4×4 grids" with "snake-like" shapes, whereas the input is a 64×64 cell grid.
- So the base result shows that the base model fails at **format and length** under this protocol. It does not directly measure its visual ability: with a larger token budget or a format-forcing prompt, it might produce parseable answers. Section 6 lists this as a limitation of the comparison.

---

## 5. Evaluation caveats

### 5.1 The base model's "exact transition map" is a scoring artifact

`scripts/evaluate_ar25_lora.py::score()` compares transition maps **without requiring the answer to be parseable**. An unparseable answer produces an empty map, which equals the empty gold map of sample 17 (the only pair with no change). The base model's reported 1/17 exact maps therefore comes from a failed answer, not a correct one. Requiring the answer to be parseable gives:

| Exact transition map | Base | Fine-tuned |
|---|---:|---:|
| As reported in `evaluation_summary.json` | 1 / 17 | 1 / 17 |
| Counting only parseable answers | **0 / 17** | 1 / 17 |

Both models score **0 / 16** on pairs that actually changed.

### 5.2 Token accuracy ≠ task accuracy

| Signal | Value | What it measures |
|---|---:|---|
| Validation token accuracy (iter 100) | 94.67 % | Next-token match on teacher-forced answers. Dominated by fixed template tokens ("Changed cells:", "Directed color transitions (initial -> final):", color names, "cells"). |
| Validation loss (iter 100) | 0.2301 | Same teacher-forced objective |
| Test exact count accuracy | 5.9 % (1/17) | The actual task |

Only a few tokens per answer carry the task-relevant numbers. A model can reach about 95 % token accuracy while getting every number wrong, and that is what happened here.

### 5.3 Statistical power and split independence

- **n = 17**, with a single no-change pair. One sample is 5.9 percentage points. A 95 % Wilson interval for 1/17 is roughly 1 %–27 %. "Base vs fine-tuned" differences in exact accuracy are not statistically meaningful. The parse-rate difference (0/17 → 17/17) is.
- The split is pair-disjoint, but **five exact image frames are shared across splits**. Results are therefore not a fully image-state-independent generalization test, although this is unlikely to have helped a model that fails on every changed pair.

---

## 6. Likely causes (hypotheses, not verified)

1. **Too little training signal for the visual task.** The run used 100 iterations at batch size 1 on 81 examples (about 1.2 epochs) with LoRA rank 4. That is enough to learn a fixed output template, but unlikely to be enough to learn precise cell-level counting over 4,096 cells.
2. **Counting hundreds of cells is a hard target for a 2B VLM.** Exact counts like 371 or 784 require enumerating cells. Vision encoders compress an image into patch tokens, and small VLMs are known to be weak at exact counting, especially for large counts.
3. **Low-resolution, upscaled inputs.** The images are 64×64 PNGs, one pixel per cell. After the processor resizes them, cell boundaries may blur, which makes thin or uniform-color region changes hard to see. Rendering each cell as an N×N pixel block (for example 8×8 → 512×512) is a cheap thing to try.
4. **Small salient objects dominate attention.** The model locks onto the small `11 → 5` object change and ignores the large region swaps between background-like colors (`9↔10`, `0↔9`, `4↔9`, `5↔9`).
5. **The training loss covers numbers only weakly.** With `--train-on-completions`, the loss is spread over every answer token, mostly template text. Getting a number wrong costs roughly as much as getting one template token wrong.

---

## 7. Limitations of this analysis

- It is based entirely on the saved prediction files. No model was re-run and no adapter weights were inspected.
- Base predictions were cut off at 512 tokens. We cannot say what the base model would have answered with a longer budget.
- Greedy decoding (temperature 0) was used for both models, and we measured no run-to-run variance.
- The causes in §6 have not been tested by ablation.

## 8. Conclusions

1. **What worked:** LoRA fine-tuning reliably fixed the output format (parse rate 0 % → 100 %) and cut latency about 5× (9.1 s → 1.7 s per answer), because the model now answers directly instead of reasoning at length.
2. **What did not work:** visual comparison and counting. On every test pair with any change, the fine-tuned count is wrong. Predictions are about 1 % of the true value, five changed pairs are reported as unchanged, and no transition cell count is exact.
3. **How to report it:** report parse rate and exact task metrics side by side. Do not present the 94.7 % validation token accuracy as accuracy on the task. Note that the base model's 1/17 exact map comes from an unparseable answer.
4. **Next steps if time permits:** score the base model with a larger token budget or a format-forcing prompt, upscale the inputs, train longer or with more pairs, add partial-credit metrics (count MAE, per-type F1), and consider an easier intermediate target such as a coarse changed-region mask or count buckets before asking for exact counts.
