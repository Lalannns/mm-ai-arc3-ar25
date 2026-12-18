import hashlib
import json
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/parquet/ar25_experiment_qa_submission_embedded.parquet"
OUTPUT = ROOT / "data/finetuning_ar25_v1"

PALETTE = {
    0: "black",
    4: "yellow",
    5: "gray",
    9: "brown",
    10: "white",
    11: "blue",
    12: "green",
}

QUESTION = (
    "Compare the initial and final images. Report the exact number "
    "of changed grid cells and every directed color transition, "
    "including its cell count. Do not infer intermediate steps."
)


def load_grid(binary):
    return np.load(BytesIO(binary))


def frame_hash(grid):
    return hashlib.sha256(grid.tobytes()).hexdigest()


def make_answer(initial, final):
    changed = initial != final
    changed_count = int(np.count_nonzero(changed))

    if changed_count == 0:
        return "Changed cells: 0.\nNo color transitions occurred."

    transitions = Counter(
        zip(initial[changed].tolist(), final[changed].tolist())
    )

    lines = [f"Changed cells: {changed_count}.",
             "Directed color transitions (initial -> final):"]

    for (old, new), count in sorted(transitions.items()):
        old_name = PALETTE.get(old, f"color {old}")
        new_name = PALETTE.get(new, f"color {new}")
        lines.append(
            f"- {old} ({old_name}) -> {new} ({new_name}): {count} cells"
        )

    return "\n".join(lines)


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Inspect it; refusing to overwrite."
        )

    rows = pq.read_table(SOURCE).to_pylist()
    groups = defaultdict(list)

    for row in rows:
        initial = load_grid(row["initial_frame_npy"])
        final = load_grid(row["final_frame_npy"])

        if initial.shape != (64, 64) or final.shape != (64, 64):
            raise ValueError(f"Unexpected grid shape: {row['experiment_id']}")

        h_initial = frame_hash(initial)
        h_final = frame_hash(final)

        # Ordered pair identity: initial -> final.
        pair_key = hashlib.sha256(
            f"{h_initial}|{h_final}".encode()
        ).hexdigest()

        groups[pair_key].append(row)

    # Every duplicate visual pair must have a consistent outcome.
    by_outcome = defaultdict(list)
    representatives = {}

    for key, group in groups.items():
        labels = {row["outcome"] for row in group}
        if len(labels) != 1:
            raise ValueError(f"Conflicting labels for pair {key}")

        by_outcome[labels.pop()].append(key)
        representatives[key] = group[0]

    # Reproduce the previously audited deterministic split.
    splits = {"train": [], "validation": [], "test": []}

    for outcome, keys in by_outcome.items():
        keys.sort(
            key=lambda key: hashlib.sha256(
                ("AR25_SPLIT_V1|" + key).encode()
            ).hexdigest()
        )

        n = len(keys)
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.10)) if n >= 10 else 0

        splits["test"].extend(keys[:n_test])
        splits["validation"].extend(keys[n_test:n_test + n_val])
        splits["train"].extend(keys[n_test + n_val:])

    OUTPUT.mkdir(parents=True)
    image_dir = OUTPUT / "images"
    image_dir.mkdir()

    manifest = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_rows": len(rows),
        "unique_visual_pairs": len(groups),
        "split_method": "deterministic grouped visual-pair split",
        "split_seed_identifier": "AR25_SPLIT_V1",
        "task": "initial-final visual grid comparison",
        "examples": [],
    }

    for split_name, keys in splits.items():
        output_rows = []

        for key in sorted(keys):
            group = [
                row for row in rows
                if hashlib.sha256(
                    (
                        frame_hash(load_grid(row["initial_frame_npy"]))
                        + "|"
                        + frame_hash(load_grid(row["final_frame_npy"]))
                    ).encode()
                ).hexdigest() == key
            ]

            row = representatives[key]
            initial = load_grid(row["initial_frame_npy"])
            final = load_grid(row["final_frame_npy"])

            image_id = key[:16]
            initial_name = f"{image_id}_initial.png"
            final_name = f"{image_id}_final.png"

            (image_dir / initial_name).write_bytes(row["initial_image_png"])
            (image_dir / final_name).write_bytes(row["final_image_png"])

            answer = make_answer(initial, final)

            output_rows.append({
                "messages": [
                    {"role": "user", "content": QUESTION},
                    {"role": "assistant", "content": answer},
                ],
                "images": [
                    f"images/{initial_name}",
                    f"images/{final_name}",
                ],
            })

            manifest["examples"].append({
                "pair_hash": key,
                "experiment_id": row["experiment_id"],
                "source_run": row["source_run"],
                "outcome": row["outcome"],
                "original_record_count": len(group),
                "split": split_name,
                "changed_cells": int(np.count_nonzero(initial != final)),
            })

        with (OUTPUT / f"{split_name}.jsonl").open("w") as f:
            for item in output_rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with (OUTPUT / "split_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    print("DATASET PREPARATION COMPLETE")
    print("Source rows:", len(rows))
    print("Unique pairs:", len(groups))

    for name, keys in splits.items():
        print(f"{name}: {len(keys)}")

    print("Output:", OUTPUT.relative_to(ROOT))
    print("Original Parquet files were not modified.")


if __name__ == "__main__":
    main()
