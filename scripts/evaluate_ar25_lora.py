from pathlib import Path
import csv
import json
import re
import time

import mlx.core as mx
from mlx_vlm import load, generate

MODEL = "LiquidAI/LFM3-VL-2B-MLX-4bit"
ADAPTER = "adapters/ar25_lora_v1"
DATA = Path("data/finetuning_ar25_v1")
OUT = Path("reports/ar25_lora_v1")

MAX_TOKENS = 512
SEED = 42

COUNT_RE = re.compile(
    r"Changed\s*cells\s*:\s*(\d+)",
    re.IGNORECASE,
)

TRANSITION_RE = re.compile(
    r"-\s*(\d+)\s*\([^)]*\)\s*->\s*"
    r"(\d+)\s*\([^)]*\)\s*:\s*(\d+)\s*cells?",
    re.IGNORECASE,
)


def parse_answer(text):
    count_match = COUNT_RE.search(text)
    transitions = {
        (int(a), int(b)): int(n)
        for a, b, n in TRANSITION_RE.findall(text)
    }

    return {
        "changed_cells": int(count_match.group(1))
        if count_match else None,
        "transitions": transitions,
        "parseable": count_match is not None,
    }


def gold_answer(row):
    return parse_answer(row["messages"][1]["content"])


def run_model(label, adapter_path=None):
    output_file = OUT / f"{label}_predictions.jsonl"

    if output_file.exists() and output_file.stat().st_size > 0:
        raise FileExistsError(
            f"{output_file} already contains results. "
            "Move or rename it before starting a fresh evaluation."
        )

    print(f"\n========== {label.upper()} ==========", flush=True)

    model, processor = load(
        MODEL,
        adapter_path=adapter_path,
    )

    with output_file.open("w", encoding="utf-8") as output:
        for index, row in enumerate(TEST_ROWS, 1):
            instruction = row["messages"][0]["content"]
            images = [str(DATA / name) for name in row["images"]]

            for image_path in images:
                if not Path(image_path).is_file():
                    raise FileNotFoundError(image_path)

            conversation = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": instruction},
                ],
            }]

            prompt = processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
            )

            if prompt.count("<|image|>") != 2:
                raise ValueError(
                    f"Expected two image placeholders, got "
                    f"{prompt.count('<|image|>')}"
                )

            start = time.time()

            result = generate(
                model,
                processor,
                prompt,
                image=images,
                max_tokens=MAX_TOKENS,
                temperature=0.0,
                enable_thinking=False,
                seed=SEED,
                verbose=False,
            )

            elapsed = time.time() - start
            raw_text = result.text.strip()
            prediction = parse_answer(raw_text)
            gold = gold_answer(row)

            record = {
                "sample_index": index,
                "images": row["images"],
                "raw_response": raw_text,
                "prediction": {
                    **prediction,
                    "transitions": {
                        f"{a},{b}": n
                        for (a, b), n in prediction["transitions"].items()
                    },
                },
                "gold": {
                    "changed_cells": gold["changed_cells"],
                    "transitions": [
                        {
                            "from": a,
                            "to": b,
                            "cells": n,
                        }
                        for (a, b), n in sorted(gold["transitions"].items())
                    ],
                },
                "elapsed_seconds": round(elapsed, 3),
            }

            output.write(json.dumps(record) + "\n")
            output.flush()

            count_ok = (
                prediction["changed_cells"] == gold["changed_cells"]
                and prediction["changed_cells"] is not None
            )
            transitions_ok = (
                prediction["transitions"] == gold["transitions"]
                and prediction["parseable"]
            )

            print(
                f"{label}: {index}/{len(TEST_ROWS)} | "
                f"count={prediction['changed_cells']} "
                f"(gold={gold['changed_cells']}, "
                f"{'OK' if count_ok else 'WRONG'}) | "
                f"transitions={'OK' if transitions_ok else 'WRONG'} | "
                f"{elapsed:.1f}s",
                flush=True,
            )

    del model, processor
    mx.clear_cache()

    print(f"Saved: {output_file}", flush=True)


def read_predictions(label):
    path = OUT / f"{label}_predictions.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def score():
    base = read_predictions("base")
    tuned = read_predictions("finetuned")

    if len(base) != len(TEST_ROWS) or len(tuned) != len(TEST_ROWS):
        raise RuntimeError(
            f"Incomplete evaluation: base={len(base)}, "
            f"fine-tuned={len(tuned)}, expected={len(TEST_ROWS)}"
        )

    results = []

    for b, f in zip(base, tuned):
        gold_count = b["gold"]["changed_cells"]
        gold_transitions = {
            (x["from"], x["to"]): x["cells"]
            for x in b["gold"]["transitions"]
        }

        bp = b["prediction"]
        fp = f["prediction"]

        def normalize(pred):
            return {
                tuple(map(int, key.split(","))): int(value)
                for key, value in pred["transitions"].items()
            }

        base_map = normalize(bp)
        tuned_map = normalize(fp)

        results.append({
            "sample_index": b["sample_index"],
            "gold_changed_cells": gold_count,
            "base_changed_cells": bp["changed_cells"],
            "finetuned_changed_cells": fp["changed_cells"],
            "base_count_correct": bp["changed_cells"] == gold_count,
            "finetuned_count_correct": fp["changed_cells"] == gold_count,
            "base_transition_exact": base_map == gold_transitions,
            "finetuned_transition_exact": tuned_map == gold_transitions,
            "base_parseable": bp["parseable"],
            "finetuned_parseable": fp["parseable"],
        })

    n = len(results)

    summary = {
        "test_examples": n,
        "base": {
            "parseable": sum(r["base_parseable"] for r in results),
            "changed_cell_count_correct": sum(
                r["base_count_correct"] for r in results
            ),
            "exact_transition_maps": sum(
                r["base_transition_exact"] for r in results
            ),
        },
        "finetuned": {
            "parseable": sum(r["finetuned_parseable"] for r in results),
            "changed_cell_count_correct": sum(
                r["finetuned_count_correct"] for r in results
            ),
            "exact_transition_maps": sum(
                r["finetuned_transition_exact"] for r in results
            ),
        },
        "evaluation_note": (
            "Pair-disjoint test split; five exact image frames are shared "
            "across dataset splits. This is not a fully image-state-independent "
            "generalization test."
        ),
    }

    for model_name in ("base", "finetuned"):
        values = summary[model_name]
        values["parse_rate"] = round(values["parseable"] / n, 4)
        values["changed_cell_accuracy"] = round(
            values["changed_cell_count_correct"] / n, 4
        )
        values["exact_transition_accuracy"] = round(
            values["exact_transition_maps"] / n, 4
        )

    (OUT / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    with (OUT / "evaluation_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n========== FINAL RESULTS ==========")
    print(json.dumps(summary, indent=2))
    print("\nSaved summary and comparison CSV in", OUT)


OUT.mkdir(parents=True, exist_ok=True)

test_path = DATA / "test.jsonl"
TEST_ROWS = [
    json.loads(line)
    for line in test_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

if not TEST_ROWS:
    raise RuntimeError("Test set is empty.")

print("Test examples:", len(TEST_ROWS))
print("Base model:", MODEL)
print("Adapter:", ADAPTER)
print("Output directory:", OUT.resolve())

base_file = OUT / "base_predictions.jsonl"
finetuned_file = OUT / "finetuned_predictions.jsonl"

if base_file.exists() and base_file.stat().st_size > 0:
    print("Reusing existing base predictions; not rerunning.")
else:
    run_model("base")

if finetuned_file.exists() and finetuned_file.stat().st_size > 0:
    raise FileExistsError(
        f"Fine-tuned predictions already exist; refusing to overwrite: {finetuned_file}"
    )
else:
    run_model("finetuned", ADAPTER)

score()
