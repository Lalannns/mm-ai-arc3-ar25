import argparse, json, re, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from arc_agi import Arcade
from arcengine import GameAction
from mlx_vlm import load, generate

GAME_ID = "ar25-0c556536"
MODEL_ID = "LiquidAI/LFM3-VL-2B-MLX-4bit"
OUTPUT = Path("reports/ar25_lora_v1/game_eval_v2")
OUTPUT.mkdir(parents=True, exist_ok=True)

PALETTE = np.array([
    (0,0,0),(0,116,217),(255,65,54),(46,204,64),(255,220,0),(170,170,170),(240,18,190),(255,133,27),
    (127,219,255),(135,12,37),(255,255,255),(60,60,60),(0,128,128),(128,0,128),(128,128,0),(200,120,80),
], dtype=np.uint8)

def state_name(obs):
    v = getattr(obs.state, "value", obs.state)
    return str(v).replace("GameState.", "")

def render_grid(grid, path):
    rgb = PALETTE[np.clip(np.asarray(grid, dtype=np.int64), 0, 15)]
    Image.fromarray(rgb).resize((512, 512), Image.Resampling.NEAREST).save(path)

def parse_action(raw, valid_actions, grid_shape):
    # Strip any thinking prefix before extracting JSON
    cleaned = raw.split("</think>")[-1].strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found: {raw[:300]}")
    obj = json.loads(match.group(0))
    action = str(obj.get("action", "")).strip()
    if action not in valid_actions:
        raise ValueError(f"Invalid action {action!r} not in {valid_actions}")
    data = obj.get("action_data", {}) or {}
    if action == "ACTION6":
        if "coordinates" in data:
            x, y = int(data["coordinates"][0]), int(data["coordinates"][1])
        else:
            x, y = int(data["x"]), int(data["y"])
        h, w = grid_shape
        if 0 <= x < 512 and 0 <= y < 512 and (x >= w or y >= h):
            x, y = min(w - 1, int(x * w / 512)), min(h - 1, int(y * h / 512))
        data = {"x": max(0, min(w - 1, x)), "y": max(0, min(h - 1, y))}
    else:
        data = {}
    return action, data, str(obj.get("reasoning", "")), obj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="adapters/ar25_lora_v1", help="Path or 'none'")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.4)
    args = ap.parse_args()

    adp = None if args.adapter.lower() == "none" else args.adapter
    tag = "base" if adp is None else Path(adp).name
    run_dir = OUTPUT / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{tag}_s{args.seed}"
    run_dir.mkdir(parents=True)

    env = Arcade().make(game_id=GAME_ID, seed=args.seed, save_recording=False, include_frame_data=True)
    obs = env.reset()
    init_levels = int(getattr(obs, "levels_completed", 0) or 0)
    win_levels = int(getattr(obs, "win_levels", 8) or 8)
    prev_grid = np.asarray(obs.frame[-1]).copy()

    model, processor = load(MODEL_ID, adapter_path=adp)
    actions, invalid_count, no_change_count = [], 0, 0

    for step in range(1, args.steps + 1):
        st = state_name(obs)
        if st in {"WIN", "GAME_OVER"}:
            break
        curr_grid = np.asarray(obs.frame[-1]).copy()
        prev_p, curr_p = run_dir / f"s{step:03d}_prev.png", run_dir / f"s{step:03d}_curr.png"
        render_grid(prev_grid, prev_p)
        render_grid(curr_grid, curr_p)

        valid = [
            (f"ACTION{i}" if isinstance(i, int) else str(i)).replace("GameAction.", "")
            for i in (getattr(obs, "available_actions", None) or [])
        ]
        valid = [v for v in valid if v in GameAction.__members__ and v != "RESET"]

        # Factual-only outcome ledger (no self-echoed prose reasoning)
        ledger = [
            {
                "step": a["step"], "action": a["action"], "data": a["action_data"],
                "changed_cells": a["changed_cells"],
                "effect": "NO_EFFECT" if a["changed_cells"] == 0 else "CHANGED",
                "levels": a["after_levels"],
            }
            for a in actions[-10:]
        ]
        tried = {a["action"] for a in actions}
        untried = [a for a in valid if a not in tried]

        repeat_warn = ""
        if len(actions) >= 2 and actions[-1]["action"] == actions[-2]["action"] and actions[-1]["changed_cells"] == 0:
            repeat_warn = f"WARNING: {actions[-1]['action']} produced 0 changed cells on the last step. You MUST choose a different action."

        instruction = (
            f"You are playing AR25 (64x64 grid). Levels: {getattr(obs, 'levels_completed', 0)}/{win_levels}. "
            f"Step {step}/{args.steps}. Available actions: {valid}. "
            f"Untried actions so far: {untried}. {repeat_warn}\n"
            f"Image 1 = previous frame. Image 2 = current frame.\n"
            f"FACTUAL HISTORY (trust this over guesses):\n{json.dumps(ledger)}\n"
            'Respond immediately with ONLY a valid JSON object (no prose before/after):\n'
            '{"reasoning":"one short sentence","action":"ACTION1","action_data":{}}'
        )
        conv = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": instruction}]}]
        prompt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)

        t0 = time.time()
        res = generate(
            model, processor, prompt, image=[str(prev_p), str(curr_p)],
            max_tokens=200, temperature=args.temperature, enable_thinking=False, seed=args.seed + step, verbose=False
        )
        dt = round(time.time() - t0, 3)
        raw = res.text.strip()

        try:
            action, data, reasoning, _ = parse_action(raw, valid, curr_grid.shape)
        except Exception as exc:
            invalid_count += 1
            print(f"Step {step:02d} [{tag}] INVALID ({exc})", flush=True)
            actions.append({
                "step": step, "action": "INVALID", "action_data": {}, "reasoning": str(exc),
                "raw_response": raw, "changed_cells": 0, "before_levels": int(getattr(obs, "levels_completed", 0) or 0),
                "after_levels": int(getattr(obs, "levels_completed", 0) or 0), "generation_seconds": dt,
            })
            prev_grid = curr_grid
            continue

        before_lvl = int(getattr(obs, "levels_completed", 0) or 0)
        obs = env.step(GameAction[action], data=data)
        after_lvl = int(getattr(obs, "levels_completed", 0) or 0)
        next_grid = np.asarray(obs.frame[-1]).copy()
        changed = int(np.count_nonzero(curr_grid != next_grid))
        if changed == 0:
            no_change_count += 1
        print(f"Step {step:02d} [{tag}]: {action} {data} | lvl {before_lvl}->{after_lvl} | chg={changed} | {dt}s", flush=True)
        actions.append({
            "step": step, "action": action, "action_data": data, "reasoning": reasoning,
            "raw_response": raw, "changed_cells": changed, "before_levels": before_lvl,
            "after_levels": after_lvl, "generation_seconds": dt,
        })
        prev_grid = curr_grid

    valid_acts = [a["action"] for a in actions if a["action"] != "INVALID"]
    summary = {
        "tag": tag, "game_id": GAME_ID, "model": MODEL_ID, "adapter": adp,
        "seed": args.seed, "temperature": args.temperature, "steps_executed": len(actions),
        "levels_completed": int(getattr(obs, "levels_completed", 0) or 0),
        "target_levels": win_levels, "final_state": state_name(obs),
        "unique_actions": sorted(set(valid_acts)), "invalid_actions": invalid_count,
        "no_change_actions": no_change_count, "actions": actions,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {run_dir / 'summary.json'} | unique={summary['unique_actions']} | invalid={invalid_count} | no_chg={no_change_count}")

if __name__ == "__main__":
    main()
