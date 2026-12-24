# AR25 LoRA Handover (Post-Break Next Steps)
- **Frozen baseline:** `adapters/ar25_lora_v1` (quarantine `v2` and `v2.1`; both 0/10 strict JSON).
- **Harness finding:** Soft `AVOID` text does not stop `ACTION1` loops after 20 zero-change steps; strict JSON drops from `8/10` (full agent prompt) to `1/25` (compact hardened prompt).
- **Next SFT iteration:** Match `17_ar25_agent_eval.py` prompts verbatim, include action targets in `validation`, enforce completion/format masking, and compare against a hard action-rotation wrapper.
