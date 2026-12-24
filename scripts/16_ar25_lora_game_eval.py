import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from arc_agi import Arcade
from arcengine import GameAction
from mlx_vlm import load, generate

GAME_ID = "ar25-0c556536"
MODEL_ID = "LiquidAI/LFM3-VL-2B-MLX-4bit"
ADAPTER = "adapters/ar25_lora_v1"

OUTPUT = Path("reports/ar25_lora_v1/game_eval")
OUTPUT.mkdir(parents=True, exist_ok=True)

PALETTE = np.array([
    (0, 0, 0), (0, 116, 217), (255, 65, 54), (46, 204, 64),
    (255, 220, 0), (170, 170, 170), (240, 18, 190), (255, 133, 27),
    (127, 219, 255), (135, 12, 37), (255, 255, 255), (60, 60, 60),
    (0, 128, 128), (128, 0, 128), (128, 128, 0), (200, 120, 80),
], dtype=np.uint8)

def state_name(obs):
    value = getattr(obs.state, "value", obs.state)
    return str(value).replace("GameState.", "")

def render_grid(grid, path):
    clipped = np.clip(np.asarray(grid, dtype=np.int64), 0, 15)
    rgb = PALETTE[clipped]
    Image.fromarray(rgb).resize(
        (512, 512), Image.Resampling.NEAREST
    ).save(path)

def parse_action(raw, valid_actions, grid_shape):
    # Extract a JSON object even if the model adds surrounding text.
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model response: {raw[:500]}")

    obj = json.loads(match.group(0))
    action = str(obj.get("action", "")).strip()

    if action not in valid_actions:
        raise ValueError(
            f"Invalid action {action!r}; available: {valid_actions}. "
            f"Response: {raw[:500]}"
        )

    data = obj.get("action_data", {})
    if not isinstance(data, dict):
        raise ValueError("action_data must be a JSON object")

    coordinate_info = None
    if action == "ACTION6":
        if "coordinates" in data:
            coords = data["coordinates"]
            if not isinstance(coords, (list, tuple)) or len(coords) != 2:
                raise ValueError("ACTION6 coordinates must be [x, y]")
            x, y = int(coords[0]), int(coords[1])
        elif "x" in data and "y" in data:
            x, y = int(data["x"]), int(data["y"])
        else:
            raise ValueError(
                "ACTION6 requires x/y fields or coordinates: [x, y]"
            )

        h, w = grid_shape
        original = {"x": x, "y": y}

        # Convert coordinates from the 512x512 rendered image if needed.
        if 0 <= x < 512 and 0 <= y < 512 and (x >= w or y >= h):
            x = min(w - 1, int(x * w / 512))
            y = min(h - 1, int(y * h / 512))
            coordinate_info = {
                "input_coordinates": original,
                "conversion": "512px image coordinates -> grid coordinates",
                "grid_coordinates": {"x": x, "y": y},
            }

        if not (0 <= x < w and 0 <= y < h):
            raise ValueError(f"Out-of-bounds coordinate: {original}")

        data = {"x": x, "y": y}
    else:
        data = {}

    return action, data, str(obj.get("reasoning", "")), coordinate_info

def main():
    max_steps = 30
    seed = 0
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUTPUT / run_id
    run_dir.mkdir(parents=True)

    print("Loading AR25 environment...", flush=True)
    arc = Arcade()
    env = arc.make(
        game_id=GAME_ID,
        seed=seed,
        save_recording=False,
        include_frame_data=True,
    )
    if env is None:
        raise RuntimeError("Could not initialize AR25")

    obs = env.reset()
    if obs is None:
        raise RuntimeError("Game reset failed")

    initial_levels = int(getattr(obs, "levels_completed", 0) or 0)
    target_levels = int(getattr(obs, "win_levels", 0) or 0)
    previous_grid = np.asarray(obs.frame[-1]).copy()

    print(
        f"Initial state={state_name(obs)}, "
        f"levels={initial_levels}/{target_levels}",
        flush=True,
    )

    print("Loading LoRA model...", flush=True)
    model, processor = load(MODEL_ID, adapter_path=ADAPTER)

    actions = []
    terminal_states = {"WIN", "GAME_OVER"}

    for step in range(1, max_steps + 1):
        current_state = state_name(obs)
        if current_state in terminal_states:
            print(f"Terminal state: {current_state}")
            break

        current_grid = np.asarray(obs.frame[-1]).copy()
        previous_path = run_dir / f"step_{step:03d}_previous.png"
        current_path = run_dir / f"step_{step:03d}_current.png"

        render_grid(previous_grid, previous_path)
        render_grid(current_grid, current_path)

        valid_actions = []
        for item in (getattr(obs, "available_actions", None) or []):
            name = f"ACTION{item}" if isinstance(item, int) else str(item)
            name = name.replace("GameAction.", "")
            if name in GameAction.__members__ and name != "RESET":
                valid_actions.append(name)

        if not valid_actions:
            raise RuntimeError("Environment returned no valid actions")

        # Give the model feedback from its recent experiments.
        recent_history = []
        for item in actions[-10:]:
            recent_history.append({
                "step": item["step"],
                "action": item["action"],
                "action_data": item["action_data"],
                "levels_before": item["before_levels"],
                "levels_after": item["after_levels"],
                "visible_cells_changed": item["changed_cells_on_frame"],
                "reasoning": item["reasoning"],
            })

        history_text = json.dumps(recent_history, ensure_ascii=False)

        instruction = f"""
You are an autonomous player solving the ARC-AGI-3 game AR25.

Your task is to discover the game mechanics and complete as many levels
as possible using only the visual observations and the available actions.

IMPORTANT PRINCIPLES:

1. OBSERVE BEFORE ACTING
Study the current board carefully. Identify visible objects, colours,
positions, repeated structures, changes and possible goals. Do not assume
that the game works like another game.

2. FORM A TESTABLE HYPOTHESIS
Before choosing an action, consider what the available actions might do.
Use evidence from the board and your previous experiments. Distinguish
observations from assumptions.

3. EXPERIMENT PURPOSEFULLY
Choose one action that can test or advance your current hypothesis.
Prefer actions that provide useful information or make plausible progress.
Do not select an action merely because it was selected previously.

4. LEARN FROM THE RESULT
The first image is the previous observation and the second is the current
observation. Compare them. Determine whether the last action produced a
visible change or level progress.
A lack of visible change is evidence: reconsider the hypothesis and try
a meaningfully different experiment. Do not repeatedly submit the same
action with the same coordinates when it has produced no effect.

5. RETAIN DISCOVERIES
Use the recent action history below. Do not forget previous failed
experiments, successful interactions or observed changes. Reuse an action
only when there is a reason supported by the observations.

6. PLAY THE GAME YOURSELF
Do not assume that a level is complete because you expect it to be.
Use the observed board and environment feedback. Continue learning
between levels; do not assume all levels have identical mechanics.

7. ACTION CONSTRAINTS
Available actions: {valid_actions}
Board dimensions: {current_grid.shape[1]} columns x {current_grid.shape[0]} rows.
For ACTION6, provide coordinates as [x, y], using grid coordinates
from 0 to 63, not image pixels.
For every other action, action_data must be an empty object.

RECENT EXPERIMENT HISTORY:
{history_text}

CURRENT PROGRESS:
Step: {step} of {max_steps}
Levels completed: {getattr(obs, 'levels_completed', 0)}
Target levels: {target_levels}
Current game state: {current_state}

DECISION:
Think through the visual evidence and the consequences of your previous
experiments. Choose the single most useful next action. Give a concise
explanation of the evidence and your current hypothesis, not a long
unstructured monologue.

Return ONLY one valid JSON object:
{{
  "reasoning": "Brief evidence-based explanation for the decision",
  "hypothesis": "What you currently believe about the game",
  "expected_effect": "What you expect this action to change",
  "action": "ACTION1",
  "action_data": {{}}
}}
"""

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

        start = time.time()
        result = generate(
            model,
            processor,
            prompt,
            image=[str(previous_path), str(current_path)],
            max_tokens=256,
            temperature=0.0,
            enable_thinking=False,
            seed=42,
            verbose=False,
        )
        elapsed = time.time() - start
        raw = result.text.strip()

        try:
            action, data, reasoning, coordinate_info = parse_action(
                raw, valid_actions, current_grid.shape
            )
        except Exception as exc:
            failure = {
                "step": step,
                "error": str(exc),
                "raw_response": raw,
                "valid_actions": valid_actions,
            }
            (run_dir / "invalid_response.json").write_text(
                json.dumps(failure, indent=2)
            )
            print(f"\nSTOP: model did not return a valid action: {exc}")
            break

        before_levels = int(getattr(obs, "levels_completed", 0) or 0)
        before_state = state_name(obs)

        next_obs = env.step(GameAction[action], data=data)
        if next_obs is None:
            raise RuntimeError(f"Environment returned None for {action}")

        after_levels = int(getattr(next_obs, "levels_completed", 0) or 0)
        after_state = state_name(next_obs)
        next_grid = np.asarray(next_obs.frame[-1]).copy()
        changed = int(np.count_nonzero(current_grid != next_grid))

        record = {
            "step": step,
            "action": action,
            "action_data": data,
            "coordinate_conversion": coordinate_info,
            "reasoning": reasoning,
            "raw_response": raw,
            "generation_seconds": round(elapsed, 3),
            "before_state": before_state,
            "after_state": after_state,
            "before_levels": before_levels,
            "after_levels": after_levels,
            "changed_cells_on_frame": changed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        actions.append(record)

        print(
            f"Step {step:02d}: {action} {data} | "
            f"levels {before_levels}->{after_levels} | "
            f"frame changes={changed} | "
            f"state={after_state} | {elapsed:.1f}s",
            flush=True,
        )

        previous_grid = current_grid
        obs = next_obs

        if after_state in terminal_states:
            print(f"Reached terminal state: {after_state}")
            break

        if target_levels and after_levels >= target_levels:
            print("All target levels completed!")
            break

    final_levels = int(getattr(obs, "levels_completed", 0) or 0)
    summary = {
        "game_id": GAME_ID,
        "model": MODEL_ID,
        "adapter": ADAPTER,
        "seed": seed,
        "target_levels": target_levels,
        "initial_levels_completed": initial_levels,
        "final_levels_completed": final_levels,
        "levels_completed_this_run": final_levels - initial_levels,
        "steps_executed": len(actions),
        "final_state": state_name(obs),
        "actions": actions,
    }

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== GAME EVALUATION ==========")
    print(json.dumps({
        key: value for key, value in summary.items()
        if key != "actions"
    }, indent=2))
    print("Full log:", run_dir / "summary.json")

    del model, processor
    mx.clear_cache()

if __name__ == "__main__":
    main()
