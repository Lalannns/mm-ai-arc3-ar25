# ar25 v2 Controlled Experiment Spec
- Split manifest: manifests/split_manifest_v2.json (7,136 frames / 1,098 episodes -> 362/25/160 after 22 boilerplate hashes; 0 cross-split overlap)
- Frame format: (64, 64) int8 palette indices in [0, 11]
- Runtime: .venv-vlm (patched mlx_vlm/trainer/vlm/cross_entropy/runtime.py image collation order)
- Output dir: adapters/ar25_lora_v2 (isolated from adapters/ar25_lora_v1)
- Backbone: LiquidAI/LFM3-VL-2B-MLX-4bit (updated from initial Qwen2.5-VL-3B note after smoke-test verification)
- LoRA config: rank=4, alpha=8, batch_size=1, train_on_completions=True
- Smoke-test note: 15-step run exited 0 (peak MLX 3.78 GB), but macOS recorded +405,492 swapout pages during the window; monitor swap delta on longer runs.
- Eval harness: evals/harness_v2.json (checkpoints 10, 30, 40; fixed_8_levels; temp=0.0; seed=42)
