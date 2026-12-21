# AR25 LoRA Adapter v1

A LoRA adapter for **`LiquidAI/LFM3-VL-2B-MLX-4bit`**, trained with **MLX-VLM** to compare two AR25 grid images (initial and final state). It reports the number of changed cells and each directed color transition.

> **Read this first.** The adapter reliably makes the model answer in the required format: 17/17 parseable on the test set, versus 0/17 for the base model. It does **not** make the model good at the visual task. Exact changed-cell count was right on 1/17 test pairs, and that pair was the only one with no change. On the 16 pairs that changed, every count is far too low. See `reports/ar25_lora_v1/AR25_Error_Analysis.md`.

## Files

| File | Contents |
|---|---|
| `adapters.safetensors` | Final LoRA weights (after iteration 100). Only the adapter, not the base model. |
| `adapter_config.json` | Adapter configuration written by `mlx_vlm.train` |
| `README.md` | This file |

The intermediate checkpoints from iterations 25, 50 and 75 are not included because inference does not need them.

## Base model

- `LiquidAI/LFM3-VL-2B-MLX-4bit` (Hugging Face). It is downloaded automatically on first load.
- 4-bit quantized MLX weights. **Requires Apple Silicon (MLX).**

## Training settings

| Setting | Value |
|---|---|
| Framework | `mlx_vlm.train` |
| Method | LoRA (`--train-type lora`) |
| LoRA rank / alpha | 4 / 8 |
| Batch size | 1 |
| Iterations | 100 (≈1.2 epochs over 81 training examples) |
| Loss | completion tokens only (`--train-on-completions`) |
| Trainable parameters | 4.117 M (≈0.215 % of the model) |
| Peak memory | ≈4.52 GB |
| Data | `data/finetuning_ar25_v1/`: 81 train / 10 validation / 17 test unique image pairs |

Training command:

```bash
python -m mlx_vlm.train \
  --model LiquidAI/LFM3-VL-2B-MLX-4bit \
  --data data/finetuning_ar25_v1 \
  --train-split train --validation-split validation \
  --train-type lora --lora-rank 4 --lora-alpha 8 \
  --batch-size 1 --iters 100 \
  --steps-per-report 5 --steps-per-eval 25 --steps-per-save 25 \
  --train-on-completions \
  --output-path adapters/ar25_lora_v1/adapters.safetensors
```

Validation during training:

| Iteration | Val. loss | Val. token accuracy |
|--:|--:|--:|
| 25 | 0.80618 | 84.89 % |
| 50 | 0.37827 | 91.79 % |
| 75 | 0.25845 | 94.15 % |
| 100 | 0.23014 | 94.67 % |

Token accuracy measures next-token prediction on teacher-forced answers. Those answers are mostly fixed template text, so token accuracy is **not** task accuracy.

## Held-out test results (17 pairs)

| Metric | Base | Base + adapter |
|---|--:|--:|
| Parseable answers | 0 / 17 | 17 / 17 |
| Exact changed-cell count | 0 / 17 | 1 / 17 |
| Exact transition map | 1 / 17* | 1 / 17 |

\* This is a scoring artifact: an unparseable empty answer matched the one test pair with no change.

The test split shares no ordered pair with the training data, but five exact image frames appear in more than one split.

## How to load

```bash
pip install mlx-vlm
```

```python
from mlx_vlm import load, generate

model, processor = load(
    "LiquidAI/LFM3-VL-2B-MLX-4bit",
    adapter_path="AR25_LoRA_Adapter",   # folder containing adapters.safetensors + adapter_config.json
)

conversation = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "image"},
        {"type": "text", "text": (
            "Compare the initial and final images. Report the exact number of "
            "changed grid cells and every directed color transition, including "
            "its cell count. Do not infer intermediate steps."
        )},
    ],
}]
prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

result = generate(
    model, processor, prompt,
    image=["initial.png", "final.png"],   # initial first, then final
    max_tokens=512, temperature=0.0, enable_thinking=False, seed=42,
)
print(result.text)
```

Expected answer format:

```
Changed cells: <N>.
Directed color transitions (initial -> final):
- <from> (<name>) -> <to> (<name>): <k> cells
```

Color indices used in the labels: 0 black, 4 yellow, 5 gray, 9 brown, 10 white, 11 blue, 12 green.

## Known limitations

- The model counts far too low on every test pair that changed (median prediction ≈1 % of the true count). It reports "0 changed" on 5 pairs that did change.
- It mostly detects the small `11 → 5` object change and misses the large region swaps.
- It sometimes invents transitions or colors that never occur in the labels (8, 13), and once fell into a repetition loop.
- Results come from only 17 test pairs.

## Reproduce / verify

From the repository root, on Apple Silicon:

```bash
python scripts/evaluate_ar25_lora.py          # base vs fine-tuned predictions
python scripts/analyze_ar25_lora_errors.py    # error analysis metrics
python scripts/package_ar25_adapter.py        # verify, load-test and build the ZIP
```
