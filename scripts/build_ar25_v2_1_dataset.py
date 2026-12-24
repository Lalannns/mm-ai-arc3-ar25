import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ACTION_JSON_RATIO = 0.65

def diff_bucket(text: str) -> str:
    m = re.search(r"Changed cells:\s*(\d+)", text)
    if not m:
        return "unknown"
    n = int(m.group(1))
    if n == 0:
        return "0"
    if n <= 50:
        return "1_50"
    if n <= 250:
        return "51_250"
    return "250_plus"

def split_for_key(key: str, val_mod: int = 5, test_mod: int = 10) -> str:
    h = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    if h % test_mod == 0:
        return "test"
    if h % val_mod == 0:
        return "validation"
    return "train"

def save_image_cell(cell, out_path: Path) -> str | None:
    if isinstance(cell, dict) and cell.get("bytes"):
        out_path.write_bytes(cell["bytes"])
        return str(out_path)
    if isinstance(cell, str) and cell:
        return cell
    return None

def build_action_rows(df: pd.DataFrame, out_dir: Path) -> dict[str, list[dict]]:
    buckets = {"train": [], "validation": [], "test": []}
    img_dir = out_dir / "images_actions"
    img_dir.mkdir(parents=True, exist_ok=True)

    clean = df[df["is_duplicate"] != True].copy()
    for _, row in clean.iterrows():
        ep = str(row.get("episode_id", row["sample_id"]))
        sid = str(row["sample_id"])
        split = split_for_key(ep)

        before_rel = Path("images_actions") / f"{sid}_before.png"
        after_rel = Path("images_actions") / f"{sid}_after.png"
        b_ok = save_image_cell(row.get("image_before"), out_dir / before_rel)
        a_ok = save_image_cell(row.get("image_after"), out_dir / after_rel)
        if not (b_ok and a_ok):
            continue

        chg = int(row.get("changed_pixels", 0) or 0)
        action = str(row["action"])
        raw_ad = row.get("action_data")
        try:
            action_data = json.loads(raw_ad) if isinstance(raw_ad, str) and raw_ad.strip() else (raw_ad or {})
        except Exception:
            action_data = {}

        obs = str(row.get("observation") or "").strip()
        if chg > 0:
            reason = f"{action} changed {chg} pixels; {obs[:90]}".strip()
        else:
            reason = f"{action} produced 0 changed pixels; avoid repeating stuck no-op."

        target = "</think>" + json.dumps(
            {"reasoning": reason, "action": action, "action_data": action_data},
            ensure_ascii=False,
        )
        prompt = (
            f"Episode {ep}, step {int(row.get('step', 0))}. "
            f"Available actions: ACTION1..ACTION7. "
            f"Prior outcome: changed_pixels={chg}. "
            f"Return JSON only after </think>."
        )
        buckets[split].append({
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": target},
            ],
            "images": [before_rel.as_posix(), after_rel.as_posix()],
        })
    return buckets

def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def stratify_diff_rows(rows: list[dict], target_n: int) -> list[dict]:
    if not rows or target_n <= 0:
        return []
    groups: dict[str, list[dict]] = {}
    for r in rows:
        assistant = next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
        groups.setdefault(diff_bucket(assistant), []).append(r)
    per_bucket = max(1, target_n // max(1, len(groups)))
    out = []
    for key in sorted(groups):
        out.extend(groups[key][:per_bucket])
    return out[:target_n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions", default="data/processed/ar25_transitions_full.parquet")
    ap.add_argument("--v1-dir", default="data/finetuning_ar25_v1")
    ap.add_argument("--out-dir", default="data/finetuning_ar25_v2_1")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_dir = Path(args.v1_dir)

    df = pd.read_parquet(args.transitions)
    action_splits = build_action_rows(df, out_dir)

    for split in ("train", "validation", "test"):
        act = action_splits[split]
        v1_rows = load_jsonl(v1_dir / f"{split}.jsonl")
        if act:
            diff_budget = int(round(len(act) * (1 - ACTION_JSON_RATIO) / ACTION_JSON_RATIO))
        else:
            diff_budget = len(v1_rows)
        diff = stratify_diff_rows(v1_rows, diff_budget)
        combined = act + diff
        with (out_dir / f"{split}.jsonl").open("w") as f:
            for item in combined:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"{split}: action={len(act)} diff={len(diff)} total={len(combined)}")

if __name__ == "__main__":
    main()
