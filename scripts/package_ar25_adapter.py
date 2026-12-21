"""Verify and package the AR25 LoRA v1 adapter for submission.

Run on the Apple Silicon Mac that holds adapters/ar25_lora_v1/ (MLX runs only
there). The adapter weights are read and never changed.

Steps:
  1. Check that adapters.safetensors, adapter_config.json and README.md exist.
  2. Parse the safetensors header (no extra dependencies) and count the
     trainable parameters. The training log reported 4.117184 M.
  3. Parse adapter_config.json and print its LoRA settings.
  4. Load the base model with the adapter through mlx_vlm and answer one test
     pair, checking that the answer is in the expected format.
     Skip this step with --skip-load-test.
  5. Write submission/AR25_LoRA_Adapter.zip containing the three files.
  6. Re-open the ZIP, CRC-check every member, compare SHA-256 hashes with the
     source files, and check that the ZIP is below 500 MB.

Usage (from the repository root):
    python scripts/package_ar25_adapter.py
    python scripts/package_ar25_adapter.py --skip-load-test
"""

from pathlib import Path
import argparse
import hashlib
import json
import re
import struct
import sys
import zipfile

MODEL = "LiquidAI/LFM3-VL-2B-MLX-4bit"
ADAPTER_DIR = Path("adapters/ar25_lora_v1")
DATA = Path("data/finetuning_ar25_v1")
OUT_ZIP = Path("submission/AR25_LoRA_Adapter.zip")
FILES = ["adapters.safetensors", "adapter_config.json", "README.md"]
EXPECTED_PARAMS = 4_117_184
MAX_ZIP_BYTES = 500 * 1024 * 1024

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
               "I16": 2, "I8": 1, "U8": 1, "U32": 4, "BOOL": 1}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(cond, msg):
    if not cond:
        sys.exit(f"FAIL: {msg}")
    print(f"  ok  {msg}")


def verify_files():
    print("[1] Files")
    for name in FILES:
        p = ADAPTER_DIR / name
        check(p.is_file() and p.stat().st_size > 0, f"{p} exists ({p.stat().st_size if p.exists() else 0:,} bytes)")


def verify_safetensors():
    print("[2] adapters.safetensors")
    path = ADAPTER_DIR / "adapters.safetensors"
    size = path.stat().st_size
    with open(path, "rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        check(0 < header_len < size, f"header length {header_len:,} is plausible")
        header = json.loads(fh.read(header_len))
    header.pop("__metadata__", None)
    total = 0
    dtypes = set()
    end = 0
    for name, info in header.items():
        n = 1
        for d in info["shape"]:
            n *= d
        total += n
        dtypes.add(info["dtype"])
        start, stop = info["data_offsets"]
        check_bytes = n * DTYPE_BYTES.get(info["dtype"], 0)
        if check_bytes and stop - start != check_bytes:
            sys.exit(f"FAIL: tensor {name} byte span {stop - start} != {check_bytes}")
        end = max(end, stop)
    check(8 + header_len + end == size, "tensor data spans the file exactly")
    lora_a = sum("lora_a" in k.lower() for k in header)
    lora_b = sum("lora_b" in k.lower() for k in header)
    print(f"      tensors={len(header)} lora_a={lora_a} lora_b={lora_b} dtypes={sorted(dtypes)}")
    print(f"      parameters={total:,} (training log: {EXPECTED_PARAMS:,})")
    check(lora_a > 0 and lora_a == lora_b, "LoRA A/B tensors present and paired")
    if total != EXPECTED_PARAMS:
        print(f"  WARN parameter count differs from the training log by {total - EXPECTED_PARAMS:,}")
    return {"tensors": len(header), "parameters": total, "dtypes": sorted(dtypes)}


def verify_config():
    print("[3] adapter_config.json")
    cfg = json.loads((ADAPTER_DIR / "adapter_config.json").read_text(encoding="utf-8"))
    check(isinstance(cfg, dict), "valid JSON object")
    interesting = {k: v for k, v in cfg.items()
                   if not isinstance(v, (dict, list)) or k in ("target_modules", "keys")}
    print("      " + json.dumps(interesting)[:800])
    for key, want in (("rank", 4), ("lora_rank", 4), ("alpha", 8), ("lora_alpha", 8)):
        if key in cfg:
            check(cfg[key] == want, f"{key} == {want}")
    return cfg


def load_test():
    print("[4] Load base model + adapter (mlx_vlm)")
    from mlx_vlm import load, generate

    model, processor = load(MODEL, adapter_path=str(ADAPTER_DIR))
    print("  ok  adapter loaded with base model")
    row = json.loads((DATA / "test.jsonl").read_text(encoding="utf-8").splitlines()[0])
    conversation = [{"role": "user", "content": [
        {"type": "image"}, {"type": "image"},
        {"type": "text", "text": row["messages"][0]["content"]}]}]
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    result = generate(model, processor, prompt,
                      image=[str(DATA / n) for n in row["images"]],
                      max_tokens=128, temperature=0.0, enable_thinking=False,
                      seed=42, verbose=False)
    text = result.text.strip()
    print("      answer: " + text.replace("\n", " | ")[:300])
    check(re.search(r"Changed\s*cells\s*:\s*\d+", text, re.I) is not None,
          "fine-tuned answer is in the expected format")
    del model, processor


def build_zip():
    print("[5] Build ZIP")
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in FILES:
            zf.write(ADAPTER_DIR / name, arcname=f"AR25_LoRA_Adapter/{name}")
    tmp.replace(OUT_ZIP)
    print(f"      wrote {OUT_ZIP}")


def verify_zip():
    print("[6] Verify ZIP")
    size = OUT_ZIP.stat().st_size
    check(size < MAX_ZIP_BYTES, f"ZIP size {size / 1024 / 1024:.2f} MB < 500 MB")
    with zipfile.ZipFile(OUT_ZIP) as zf:
        check(zf.testzip() is None, "all members pass CRC check")
        names = sorted(zf.namelist())
        check(names == sorted(f"AR25_LoRA_Adapter/{n}" for n in FILES), f"members: {names}")
        for name in FILES:
            h = hashlib.sha256(zf.read(f"AR25_LoRA_Adapter/{name}")).hexdigest()
            check(h == sha256(ADAPTER_DIR / name), f"{name} sha256 {h[:16]}... matches source")
    print(f"      ZIP sha256: {sha256(OUT_ZIP)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-load-test", action="store_true",
                    help="skip the mlx_vlm load + one-sample inference check")
    args = ap.parse_args()

    verify_files()
    verify_safetensors()
    verify_config()
    if args.skip_load_test:
        print("[4] Load test SKIPPED (--skip-load-test): do not claim the adapter was load-tested")
    else:
        load_test()
    build_zip()
    verify_zip()
    print("\nDONE: submission/AR25_LoRA_Adapter.zip is ready.")


if __name__ == "__main__":
    main()
