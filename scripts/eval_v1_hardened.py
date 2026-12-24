import argparse, json, re, time
from pathlib import Path
from arc_agi import Arcade
try:
    from arc_agi.interface import GameAction
except ImportError:
    try:
        from arc_agi.types import GameAction
    except ImportError:
        GameAction = None
from mlx_vlm import load, generate

def parse_strict_json(raw: str) -> dict | None:
    tail = raw.split("</think>")[-1].strip() if "</think>" in raw else raw.strip()
    match = re.search(r"\{.*\}", tail, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) and "action" in obj else None
    except Exception:
        return None

def parse_fallback_action(raw: str) -> str | None:
    m = re.search(r"\bACTION[1-7]\b", raw)
    return m.group(0) if m else None

def build_prompt(processor, step: int, max_steps: int, history: list[dict], avoid: list[str]) -> str:
    avoid_line = f"AVOID repeating: {', '.join(avoid)}." if avoid else "No blocked actions."
    hist_txt = json.dumps(history[-4:], ensure_ascii=False)
    msg = (
        f"AR25 grid game (step {step}/{max_steps}). Available: ACTION1..ACTION7. "
        f"{avoid_line} Recent history: {hist_txt}. "
        f"Return JSON only: {{\"reasoning\":\"...\",\"action\":\"ACTION1\",\"action_data\":{{}}}}"
    )
    return processor.apply_chat_template(
        [{"role": "user", "content": msg}],
        add_generation_prompt=True,
        tokenize=False,
    )


def resolve_game_action(name: str, env=None):
    if GameAction is not None:
        if hasattr(GameAction, name):
            return getattr(GameAction, name)
        for member in GameAction:
            if getattr(member, "name", "") == name:
                return member
    if env is not None and hasattr(env, "action_space"):
        space = getattr(env, "action_space")
        if isinstance(space, (list, tuple)):
            for item in space:
                if getattr(item, "name", str(item)) == name:
                    return item
    return name

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM3-VL-2B-MLX-4bit")
    ap.add_argument("--adapter", default="adapters/ar25_lora_v1")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=200)
    args = ap.parse_args()

    adapter_path = Path(args.adapter)
    out_dir = Path("reports") / adapter_path.name / "game_eval_hardened"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, processor = load(args.model, adapter_path=str(adapter_path))
    arc = Arcade()
    env = arc.make("ar25", include_frame_data=True)
    obs = env.reset()

    history = []
    avoid = []
    consecutive_no_change = 0
    strict_valid = 0
    repaired_used = 0
    rows = []

    for step in range(1, args.steps + 1):
        t0 = time.time()
        prompt = build_prompt(processor, step, args.steps, history, avoid)
        res = generate(
            model, processor, prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            enable_thinking=False,
            verbose=False,
        )
        raw = getattr(res, "text", str(res))
        parsed = parse_strict_json(raw)
        mode = "strict_json"
        if parsed and re.fullmatch(r"ACTION[1-7]", str(parsed.get("action", ""))):
            action = parsed["action"]
            action_data = parsed.get("action_data") if isinstance(parsed.get("action_data"), dict) else {}
            strict_valid += 1
        else:
            fb = parse_fallback_action(raw)
            mode = "fallback_regex" if fb else "fallback_default"
            action = fb or next((f"ACTION{i}" for i in range(1, 8) if f"ACTION{i}" not in avoid), "ACTION1")
            action_data = {}
            repaired_used += 1

        prev_frame = obs.frame[-1] if getattr(obs, "frame", None) else None
        game_action = resolve_game_action(action, env)
        override_applied = False
        exec_action = action
        if consecutive_no_change >= 2 and action in avoid:
            candidates = [f"ACTION{i}" for i in range(1, 8) if f"ACTION{i}" not in avoid]
            if candidates:
                exec_action = candidates[(step + args.seed) % len(candidates)]
                override_applied = True
        game_action = resolve_game_action(exec_action, env)
        obs = env.step(game_action, data=action_data)
        curr_frame = obs.frame[-1] if getattr(obs, "frame", None) else None
        changed = 0 if (prev_frame is None or curr_frame is None) else int((prev_frame != curr_frame).sum())

        if changed == 0:
            consecutive_no_change += 1
            if consecutive_no_change >= 2 and action not in avoid:
                avoid.append(action)
        else:
            consecutive_no_change = 0

        rec = {
            "step": step,
            "mode": mode,
            "raw_action": action,
            "exec_action": exec_action,
            "override_applied": override_applied,
            "changed_cells": changed,
            "consecutive_no_change": consecutive_no_change,
            "avoid_after": list(avoid),
            "elapsed_s": round(time.time() - t0, 3),
        }
        rows.append(rec)
        history.append({"step": step, "raw_action": action,
            "exec_action": exec_action,
            "override_applied": override_applied, "changed_cells": changed})
        print(f"Step {step:02d} [{mode}] raw={action} exec={exec_action} override={override_applied} changed={changed} avoid={avoid}")

    summary = {
        "adapter": str(adapter_path),
        "steps": args.steps,
        "seed": args.seed,
        "temperature": args.temperature,
        "strict_json_valid": strict_valid,
        "repaired_used": repaired_used,
        "no_change_steps": sum(1 for r in rows if r["changed_cells"] == 0),
        "unique_raw_actions": sorted({r["raw_action"] for r in rows}),
        "unique_exec_actions": sorted({r["exec_action"] for r in rows}),
        "overrides_used": sum(1 for r in rows if r["override_applied"]),
        "rows": rows,
    }
    out_file = out_dir / f"s{args.seed}_steps{args.steps}.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print("SAVED:", out_file, "| strict:", f"{strict_valid}/{args.steps}", "| repaired:", repaired_used, "| unique:", summary["unique_exec_actions"], "| overrides:", summary["overrides_used"])

if __name__ == "__main__":
    main()
