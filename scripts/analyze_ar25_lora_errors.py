"""Error analysis for the AR25 LoRA v1 evaluation.

Reads the saved prediction files in reports/ar25_lora_v1/ (no model is run,
nothing is retrained) and writes reports/ar25_lora_v1/error_analysis_metrics.json.

Usage:
    python scripts/analyze_ar25_lora_errors.py
"""

from collections import Counter
from pathlib import Path
import json
import statistics

REPORT = Path("reports/ar25_lora_v1")
DATA = Path("data/finetuning_ar25_v1")


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def gold_map(row):
    return {(t["from"], t["to"]): t["cells"] for t in row["gold"]["transitions"]}


def pred_map(row):
    return {
        tuple(map(int, k.split(","))): int(v)
        for k, v in row["prediction"]["transitions"].items()
    }


def label_counts(path):
    import re

    counts = []
    for row in load_jsonl(path):
        m = re.search(r"Changed cells:\s*(\d+)", row["messages"][1]["content"])
        counts.append(int(m.group(1)))
    return counts


def summarize(values):
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": round(statistics.mean(values), 2),
        "max": max(values),
        "zero": sum(v == 0 for v in values),
    }


def analyze_model(rows):
    per_sample = []
    tp = fp = fn = 0
    for r in rows:
        gold = gold_map(r)
        pred = pred_map(r)
        g_keys, p_keys = set(gold), set(pred)
        tp += len(g_keys & p_keys)
        fp += len(p_keys - g_keys)
        fn += len(g_keys - p_keys)
        gold_count = r["gold"]["changed_cells"]
        pred_count = r["prediction"]["changed_cells"]
        sum_pred_transitions = sum(pred.values())
        per_sample.append({
            "sample_index": r["sample_index"],
            "gold_changed_cells": gold_count,
            "pred_changed_cells": pred_count,
            "abs_error": None if pred_count is None else abs(pred_count - gold_count),
            "pred_over_gold": (
                None if pred_count is None or gold_count == 0
                else round(pred_count / gold_count, 4)
            ),
            "gold_transition_types": len(g_keys),
            "pred_transition_types": len(p_keys),
            "transition_types_correct": len(g_keys & p_keys),
            "spurious_transition_types": sorted(f"{a}->{b}" for a, b in p_keys - g_keys),
            "missed_transition_types": sorted(f"{a}->{b}" for a, b in g_keys - p_keys),
            "exact_cell_count_on_shared_types": sum(
                pred[k] == gold[k] for k in g_keys & p_keys
            ),
            "pred_count_equals_sum_of_transitions": (
                pred_count == sum_pred_transitions if pred_count is not None else None
            ),
            "raw_ends_without_answer": "Changed cells" not in r["raw_response"],
            "has_think_close": "</think>" in r["raw_response"],
            "elapsed_seconds": r.get("elapsed_seconds"),
        })

    parsed = [s for s in per_sample if s["pred_changed_cells"] is not None]
    nonzero_gold = [s for s in parsed if s["gold_changed_cells"] > 0]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "parseable": len(parsed),
        "count_exact": sum(s["abs_error"] == 0 for s in parsed),
        "count_mae_on_parseable": (
            round(statistics.mean(s["abs_error"] for s in parsed), 2) if parsed else None
        ),
        "count_median_abs_error": (
            statistics.median(s["abs_error"] for s in parsed) if parsed else None
        ),
        "predicted_zero_when_gold_nonzero": sum(
            s["pred_changed_cells"] == 0 for s in nonzero_gold
        ),
        "undercount_on_nonzero_gold": sum(
            s["pred_changed_cells"] < s["gold_changed_cells"] for s in nonzero_gold
        ),
        "overcount_on_nonzero_gold": sum(
            s["pred_changed_cells"] > s["gold_changed_cells"] for s in nonzero_gold
        ),
        "median_pred_over_gold_nonzero": (
            statistics.median(s["pred_over_gold"] for s in nonzero_gold)
            if nonzero_gold else None
        ),
        "predicted_count_values": dict(sorted(Counter(
            s["pred_changed_cells"] for s in parsed).items())),
        "transition_type_tp": tp,
        "transition_type_fp": fp,
        "transition_type_fn": fn,
        "transition_type_precision": None if precision is None else round(precision, 4),
        "transition_type_recall": None if recall is None else round(recall, 4),
        "internal_consistency_count_eq_sum": sum(
            bool(s["pred_count_equals_sum_of_transitions"]) for s in parsed
        ),
        "responses_without_final_answer": sum(s["raw_ends_without_answer"] for s in per_sample),
        "mean_elapsed_seconds": round(statistics.mean(
            s["elapsed_seconds"] for s in per_sample if s["elapsed_seconds"] is not None), 3),
        "per_sample": per_sample,
    }


def main():
    base = load_jsonl(REPORT / "base_predictions.jsonl")
    tuned = load_jsonl(REPORT / "finetuned_predictions.jsonl")
    assert len(base) == len(tuned) == 17, (len(base), len(tuned))

    gold_transition_types = Counter()
    for r in base:
        for k in gold_map(r):
            gold_transition_types[f"{k[0]}->{k[1]}"] += 1
    tuned_transition_types = Counter()
    for r in tuned:
        for k in pred_map(r):
            tuned_transition_types[f"{k[0]}->{k[1]}"] += 1

    out = {
        "label_distribution_changed_cells": {
            split: summarize(label_counts(DATA / f"{split}.jsonl"))
            for split in ("train", "validation", "test")
        },
        "gold_transition_type_frequency_test": dict(gold_transition_types.most_common()),
        "finetuned_transition_type_frequency_test": dict(tuned_transition_types.most_common()),
        "base": analyze_model(base),
        "finetuned": analyze_model(tuned),
        "scoring_note": (
            "evaluate_ar25_lora.py scores exact transition maps without requiring a "
            "parseable answer, so an unparseable base answer (empty map) matches the "
            "empty gold map of the single no-change sample."
        ),
    }
    path = REPORT / "error_analysis_metrics.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {path}")
    for label in ("base", "finetuned"):
        m = {k: v for k, v in out[label].items() if k != "per_sample"}
        print(label, json.dumps(m, indent=1))
    print(json.dumps(out["label_distribution_changed_cells"], indent=1))
    print(json.dumps(out["gold_transition_type_frequency_test"]))
    print(json.dumps(out["finetuned_transition_type_frequency_test"]))


if __name__ == "__main__":
    main()
