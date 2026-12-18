
import csv
import json
import re
import time
from pathlib import Path
from statistics import mean

from mlx_vlm import load, generate


MODEL = "LiquidAI/LFM3-VL-2B-MLX-4bit"
BASE = Path("reports/vlm_eval_sample")
IMAGE_DIR = BASE / "input_images"
GOLD_FILE = BASE / "gold_manifest.json"

RESULTS_FILE = BASE / "vlm_predictions.jsonl"
CSV_FILE = BASE / "vlm_scored_results.csv"
ERROR_FILE = BASE / "vlm_wrong_answers.csv"
SUMMARY_FILE = BASE / "vlm_evaluation_summary.json"

PROMPT = (
    "Compare these two images of a 64x64 colored grid.\n"
    "Image 1:\n<|image|>\n"
    "Image 2:\n<|image|>\n"
    "Determine whether every cell is exactly identical "
    "or whether at least one cell differs.\n"
    "Reply with exactly one word: IDENTICAL or DIFFERENT."
)


def parse_prediction(text):
    matches = set(
        re.findall(r"\bIDENTICAL\b|\bDIFFERENT\b", text.upper())
    )

    if len(matches) == 1:
        return matches.pop()

    return "INVALID"


def metrics_for_class(rows, label):
    tp = sum(
        r["ground_truth"] == label and r["prediction"] == label
        for r in rows
    )
    fp = sum(
        r["ground_truth"] != label and r["prediction"] == label
        for r in rows
    )
    fn = sum(
        r["ground_truth"] == label and r["prediction"] != label
        for r in rows
    )
    support = sum(r["ground_truth"] == label for r in rows)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / support if support else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "support": support,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    BASE.mkdir(parents=True, exist_ok=True)

    # Read only sample IDs and image paths before inference.
    manifest = json.loads(GOLD_FILE.read_text(encoding="utf-8"))

    print("Loading model:", MODEL)
    start_load = time.time()

    model, processor = load(MODEL)

    load_seconds = time.time() - start_load
    print(f"Model loaded in {load_seconds:.1f} seconds")
    print("Starting 40-example evaluation...")

    # Start a fresh prediction file.
    with RESULTS_FILE.open("w", encoding="utf-8") as output:
        for index, item in enumerate(manifest, 1):
            image1 = IMAGE_DIR / Path(item["initial_image"]).name
            image2 = IMAGE_DIR / Path(item["final_image"]).name

            if not image1.exists() or not image2.exists():
                raise FileNotFoundError(
                    f"Missing image for {item['sample_id']}"
                )

            start = time.time()

            result = generate(
                model,
                processor,
                prompt=PROMPT,
                image=[str(image1), str(image2)],
                max_tokens=64,
                temperature=0.0,
                enable_thinking=False,
                seed=42,
                verbose=False,
            )

            elapsed = time.time() - start
            raw_text = result.text.strip()
            prediction = parse_prediction(raw_text)

            record = {
                "sample_id": item["sample_id"],
                "raw_response": raw_text,
                "prediction": prediction,
                "elapsed_seconds": elapsed,
                "prompt_tokens": result.prompt_tokens,
                "generation_tokens": result.generation_tokens,
                "generation_tps": result.generation_tps,
                "peak_memory": result.peak_memory,
            }

            output.write(json.dumps(record) + "\n")
            output.flush()

            print(
                f"[{index:02d}/40] "
                f"{item['sample_id']}: {prediction} "
                f"({elapsed:.1f}s)"
            )

    # Only now load the gold labels for scoring.
    predictions = [
        json.loads(line)
        for line in RESULTS_FILE.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    prediction_map = {
        r["sample_id"]: r for r in predictions
    }

    scored = []

    for item in manifest:
        prediction = prediction_map[item["sample_id"]]

        scored.append({
            "sample_id": item["sample_id"],
            "experiment_id": item["experiment_id"],
            "ground_truth": item["ground_truth"],
            "prediction": prediction["prediction"],
            "correct": (
                prediction["prediction"] == item["ground_truth"]
            ),
            "raw_response": prediction["raw_response"],
            "elapsed_seconds": prediction["elapsed_seconds"],
            "peak_memory": prediction["peak_memory"],
        })

    total = len(scored)
    correct = sum(r["correct"] for r in scored)
    accuracy = correct / total if total else 0

    identical = metrics_for_class(scored, "IDENTICAL")
    different = metrics_for_class(scored, "DIFFERENT")

    balanced_accuracy = mean([
        identical["recall"],
        different["recall"],
    ])

    invalid = sum(r["prediction"] == "INVALID" for r in scored)
    wrong = [r for r in scored if not r["correct"]]

    with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scored[0].keys())
        writer.writeheader()
        writer.writerows(scored)

    with ERROR_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scored[0].keys())
        writer.writeheader()
        writer.writerows(wrong)

    summary = {
        "model": MODEL,
        "sample_size": total,
        "correct": correct,
        "incorrect": total - correct,
        "invalid_predictions": invalid,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "identical_metrics": identical,
        "different_metrics": different,
        "model_load_seconds": load_seconds,
        "mean_inference_seconds": mean(
            r["elapsed_seconds"] for r in scored
        ),
        "mean_peak_memory": mean(
            r["peak_memory"] for r in predictions
        ),
        "evaluation_type": "binary visual state comparison",
        "seed": 42,
        "temperature": 0.0,
        "thinking_enabled": False,
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Total examples:       {total}")
    print(f"Correct:              {correct}")
    print(f"Incorrect:            {total - correct}")
    print(f"Invalid predictions:  {invalid}")
    print(f"Accuracy:             {accuracy:.2%}")
    print(f"Balanced accuracy:    {balanced_accuracy:.2%}")
    print(f"IDENTICAL recall:     {identical['recall']:.2%}")
    print(f"DIFFERENT recall:     {different['recall']:.2%}")
    print(f"IDENTICAL F1:         {identical['f1']:.2%}")
    print(f"DIFFERENT F1:         {different['f1']:.2%}")

    print("\nSaved:")
    print(RESULTS_FILE)
    print(CSV_FILE)
    print(ERROR_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
