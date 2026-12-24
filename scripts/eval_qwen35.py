import json
import math
import os
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_SNAP = os.path.expanduser(
    r"~\.cache\huggingface\hub\models--Qwen--Qwen3.5-4B-Base\snapshots\1001bb4d826a52d1f399e183466143f4da7b741b"
)


def merge_shft_lora(model, out_dir):
    manifest_path = os.path.join(out_dir, "lora_manifest.json")
    weights_path = os.path.join(out_dir, "lora_weights.bin")
    with open(manifest_path, encoding="utf-8") as f:
        raw = f.read().replace("\\", "/")
        manifest = json.loads(raw)

    # Locate language_model layers inside Qwen3_5ForConditionalGeneration or Qwen3_5ForCausalLM
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    merged_cnt = 0

    with open(weights_path, "rb") as bf:
        for entry in manifest["layers"]:
            l = entry["layer"]
            scale = entry["scale"]
            if entry["final_rank"] == 0 or not entry["adapters"]:
                continue
            layer_mod = lm.layers[l]
            for ad in entry["adapters"]:
                r = ad["rank"]
                in_d = ad["in_dim"]
                out_d = ad["out_dim"]
                bf.seek(ad["a_off"])
                A = torch.from_numpy(np.frombuffer(bf.read(r * in_d * 4), dtype=np.float32).copy()).view(r, in_d)
                bf.seek(ad["b_off"])
                B = torch.from_numpy(np.frombuffer(bf.read(out_d * r * 4), dtype=np.float32).copy()).view(out_d, r)

                # Navigate attribute path e.g. "mlp.gate_proj" or "linear_attn.out_proj"
                sub = layer_mod
                for part in ad["name"].split("."):
                    sub = getattr(sub, part)
                delta = (scale * (B @ A)).to(sub.weight.dtype)
                with torch.no_grad():
                    sub.weight.add_(delta)
                merged_cnt += 1

    print(f"Merged {merged_cnt} SHFT LoRA adapters into Qwen3.5-4B-Base.")


def generate_responses(model, tok, prompts, max_new_tokens=96):
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248044
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [eos_id] + ([im_end_id] if im_end_id is not None and im_end_id != eos_id else [])
    results = []
    for p in prompts:
        prompt_str = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
        inp = tok(prompt_str, return_tensors="pt")
        with torch.no_grad():
            out_ids = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=eos_id,
            )
        gen = tok.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append(gen.strip())
    return results


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs_qwen35"
    data_dir = sys.argv[2] if len(sys.argv) > 2 else "data_qwen35"

    tok = AutoTokenizer.from_pretrained(MODEL_SNAP, local_files_only=True)

    # Use real held-out prompts from validation split + clean Japanese instruction prompts
    prompts = [
        "人工知能（AI）におけるファインチューニングとは何ですか？わかりやすく簡潔に説明してください。",
        "日本の四季の特徴を3つのポイントにまとめて教えてください。",
    ]
    val_json = os.path.join(data_dir, "val_samples.json")
    if os.path.exists(val_json):
        with open(val_json, encoding="utf-8") as f:
            vs = json.load(f)
        if vs:
            prompts.insert(0, vs[0]["user"])

    print("Loading Qwen3.5-4B-Base (BEFORE SHFT Fine-Tuning)...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_SNAP, torch_dtype=torch.bfloat16, local_files_only=True)
    model.eval()
    before_res = generate_responses(model, tok, prompts, max_new_tokens=80)

    print("Merging SHFT v2.0 trained LoRA adapters (AFTER SHFT Fine-Tuning)...")
    merge_shft_lora(model, out_dir)
    after_res = generate_responses(model, tok, prompts, max_new_tokens=80)

    report = []
    print("\n================ BEFORE vs AFTER GENERATION COMPARISON ================")
    for i, p in enumerate(prompts):
        print(f"\n[Prompt {i+1}] {p}")
        print(f"  [BEFORE (Qwen3.5-4B-Base)]:\n    {before_res[i]}")
        print(f"  [AFTER  (SHFT v2.0 SFT)  ]:\n    {after_res[i]}")
        report.append({"prompt": p, "before": before_res[i], "after": after_res[i]})

    with open(os.path.join(out_dir, "generation_compare.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved generation comparison to {os.path.join(out_dir, 'generation_compare.json')}")


if __name__ == "__main__":
    main()
