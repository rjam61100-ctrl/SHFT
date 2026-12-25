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

GEN_PROMPTS = [
    "人工知能（AI）におけるファインチューニングとは何ですか？わかりやすく簡潔に説明してください。",
    "日本の四季の特徴をそれぞれ1文ずつ、箇条書きでまとめてください。",
    "Pythonでフィボナッチ数列の第n項を効率よく計算する関数を書いてください。",
    "「りんごが3つ、みかんが5つあります。みかんを2つ食べ、りんごを4つ買い足しました。今、果物は全部で何個ありますか？」途中計算も示してください。",
    "地球温暖化の原因と、個人レベルでできる具体的な対策を3つ挙げてください。",
    "REST APIとGraphQLの違いを表形式または箇条書きでわかりやすく比較してください。",
]

MC_QUESTIONS = [
    {"q": "日本の首都はどこですか？", "choices": ["東京", "大阪", "京都", "名古屋"], "ans": 0},
    {"q": "水の化学式はどれですか？", "choices": ["CO2", "H2O", "O2", "NaCl"], "ans": 1},
    {"q": "太陽系で最も太陽に近い惑星はどれですか？", "choices": ["金星", "地球", "水星", "火星"], "ans": 2},
    {"q": "1日は何秒ですか？", "choices": ["3600秒", "36000秒", "43200秒", "86400秒"], "ans": 3},
    {"q": "光合成で植物が吸収する気体はどれですか？", "choices": ["酸素", "二酸化炭素", "窒素", "水素"], "ans": 1},
    {"q": "プログラミング言語Pythonの作者は誰ですか？", "choices": ["Guido van Rossum", "Linus Torvalds", "James Gosling", "Bjarne Stroustrup"], "ans": 0},
    {"q": "日本の最高峰の山はどれですか？", "choices": ["北岳", "穂高岳", "富士山", "阿蘇山"], "ans": 2},
    {"q": "DNAの二重らせん構造を発見した研究者の一人は誰ですか？", "choices": ["アイザック・ニュートン", "アルベルト・アインシュタイン", "ジェームズ・ワトソン", "マイケル・ファラデー"], "ans": 2},
    {"q": "HTTPステータスコード404が意味するものはどれですか？", "choices": ["成功", "権限なし", "見つからない", "サーバーエラー"], "ans": 2},
    {"q": "三角形の内角の和は何度ですか？", "choices": ["90度", "180度", "270度", "360度"], "ans": 1},
    {"q": "音の速さが最も速い媒質はどれですか？", "choices": ["真空", "空気", "水", "鉄"], "ans": 3},
    {"q": "「源氏物語」の作者は誰ですか？", "choices": ["清少納言", "紫式部", "和泉式部", "吉田兼好"], "ans": 1},
]


def merge_shft_lora(model, out_dir):
    manifest_path = os.path.join(out_dir, "lora_manifest.json")
    weights_path = os.path.join(out_dir, "lora_weights.bin")
    with open(manifest_path, encoding="utf-8") as f:
        raw = f.read().replace("\\", "/")
        manifest = json.loads(raw)

    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    merged_cnt = 0
    with open(weights_path, "rb") as bf:
        for entry in manifest["layers"]:
            scale = entry["scale"]
            if entry["final_rank"] == 0 or not entry["adapters"]:
                continue
            layer_mod = lm.layers[entry["layer"]]
            for ad in entry["adapters"]:
                r, in_d, out_d = ad["rank"], ad["in_dim"], ad["out_dim"]
                bf.seek(ad["a_off"])
                A = torch.from_numpy(np.frombuffer(bf.read(r * in_d * 4), dtype=np.float32).copy()).view(r, in_d)
                bf.seek(ad["b_off"])
                B = torch.from_numpy(np.frombuffer(bf.read(out_d * r * 4), dtype=np.float32).copy()).view(out_d, r)
                sub = layer_mod
                for part in ad["name"].split("."):
                    sub = getattr(sub, part)
                delta = (scale * (B @ A)).to(sub.weight.dtype)
                with torch.no_grad():
                    sub.weight.add_(delta)
                merged_cnt += 1
    return merged_cnt


def score_mc(model, tok):
    correct = 0
    details = []
    for item in MC_QUESTIONS:
        prompt = f"<|im_start|>user\n{item['q']}<|im_end|>\n<|im_start|>assistant\n答え："
        p_ids = tok.encode(prompt, add_special_tokens=False)
        scores = []
        for ch in item["choices"]:
            c_ids = tok.encode(ch, add_special_tokens=False)
            full = torch.tensor([p_ids + c_ids], dtype=torch.long)
            with torch.no_grad():
                logits = model(full).logits[0]
            logp = torch.log_softmax(logits[len(p_ids)-1:-1].float(), dim=-1)
            ll = sum(logp[i, c_ids[i]].item() for i in range(len(c_ids)))
            scores.append(ll / max(1, len(c_ids)))
        pred = int(np.argmax(scores))
        ok = (pred == item["ans"])
        if ok:
            correct += 1
        details.append({"q": item["q"], "pred": item["choices"][pred], "gold": item["choices"][item["ans"]], "ok": ok})
    return correct, len(MC_QUESTIONS), details


def eval_val_ppl_hf(model, data_dir, max_samples=8):
    if os.path.isfile(data_dir):
        data_dir = os.path.dirname(data_dir)
    meta_path = os.path.join(data_dir, "dataset_meta.json")
    if not os.path.exists(meta_path):
        return 0.0, 0.0, 0
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    seq_len = meta["seq_len"]
    vi_p = os.path.join(data_dir, "val_in.bin")
    vt_p = os.path.join(data_dir, "val_tgt.bin")
    if not (os.path.exists(vi_p) and os.path.exists(vt_p)):
        return 0.0, 0.0, 0
    vi = np.fromfile(vi_p, dtype=np.uint32).reshape(-1, seq_len)[:max_samples]
    vt = np.fromfile(vt_p, dtype=np.uint32).reshape(-1, seq_len)[:max_samples]
    tot_loss, tot_tok = 0.0, 0
    for i in range(len(vi)):
        valid_mask = (vt[i] != 0xFFFFFFFF)
        if not valid_mask.any():
            continue
        last_valid = int(np.where(valid_mask)[0][-1]) + 1
        inp = torch.from_numpy(vi[i, :last_valid].astype(np.int64)).unsqueeze(0)
        tgt = torch.from_numpy(vt[i, :last_valid].astype(np.int64))
        vm = torch.from_numpy(valid_mask[:last_valid])
        with torch.no_grad():
            logits = model(inp).logits[0].float()
        loss_vec = torch.nn.functional.cross_entropy(logits[vm], tgt[vm], reduction="sum")
        tot_loss += loss_vec.item()
        tot_tok += int(vm.sum().item())
    avg = tot_loss / max(1, tot_tok)
    return avg, math.exp(avg), tot_tok


def generate_all(model, tok, prompts, max_new_tokens=160):
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248044
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [eos_id] + ([im_end_id] if im_end_id is not None and im_end_id != eos_id else [])
    outs = []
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
        gen_ids = out_ids[0][inp["input_ids"].shape[1]:]
        stopped_clean = any(int(x) in stop_ids for x in gen_ids)
        gen = tok.decode(gen_ids, skip_special_tokens=True).strip()
        outs.append({"prompt": p, "response": gen, "tokens": int(len(gen_ids)), "stopped_clean": stopped_clean})
    return outs


def run_eval_one(label, adapter_dir, data_dir, tok, val_prompts):
    print(f"\n=== Evaluating [{label}] ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_SNAP, dtype=torch.bfloat16, local_files_only=True)
    model.eval()
    merged = 0
    if adapter_dir:
        merged = merge_shft_lora(model, adapter_dir)
        print(f"  Merged {merged} LoRA adapters from {adapter_dir}")
    vl, vp, vt = eval_val_ppl_hf(model, data_dir, max_samples=8)
    print(f"  HF Val Loss={vl:.4f} | Val PPL={vp:.2f} ({vt} supervised tokens)")
    ok, tot, mc_det = score_mc(model, tok)
    print(f"  JP Knowledge MC Accuracy: {ok}/{tot} ({ok/tot*100:.1f}%)")
    gens = generate_all(model, tok, val_prompts + GEN_PROMPTS, max_new_tokens=128)
    clean_stop = sum(1 for g in gens if g["stopped_clean"])
    avg_len = float(np.mean([g["tokens"] for g in gens]))
    print(f"  Generation: clean_stop={clean_stop}/{len(gens)} | avg_tokens={avg_len:.1f}")
    del model
    return {
        "label": label,
        "merged_adapters": merged,
        "hf_val_loss": vl,
        "hf_val_ppl": vp,
        "mc_correct": ok,
        "mc_total": tot,
        "mc_acc_pct": ok / tot * 100.0,
        "mc_details": mc_det,
        "clean_stop_count": clean_stop,
        "total_prompts": len(gens),
        "avg_gen_tokens": avg_len,
        "generations": gens,
    }


def main():
    lora_dir = sys.argv[1] if len(sys.argv) > 1 else "exp_lora_2048"
    shft_dir = sys.argv[2] if len(sys.argv) > 2 else "exp_shft_2048"
    data_dir = sys.argv[3] if len(sys.argv) > 3 else "data_qwen35_2048"

    tok = AutoTokenizer.from_pretrained(MODEL_SNAP, local_files_only=True)
    if os.path.isfile(data_dir):
        data_dir = os.path.dirname(data_dir)
    val_prompts = []
    vp = os.path.join(data_dir, "val_samples.json")
    if os.path.exists(vp):
        with open(vp, encoding="utf-8") as f:
            vs = json.load(f)
        val_prompts = [x["user"] for x in vs[:2] if isinstance(x, dict) and x.get("user")]

    results = {}
    results["base"] = run_eval_one("Base (Qwen3.5-4B-Base)", None, data_dir, tok, val_prompts)
    same_dir = os.path.abspath(lora_dir) == os.path.abspath(shft_dir)
    if same_dir:
        if os.path.exists(os.path.join(shft_dir, "lora_manifest.json")):
            results["trained"] = run_eval_one("SHFT チューニング済み", shft_dir, data_dir, tok, val_prompts)
    else:
        if os.path.exists(os.path.join(lora_dir, "lora_manifest.json")):
            results["lora"] = run_eval_one("Dense LoRA (32L)", lora_dir, data_dir, tok, val_prompts)
        if os.path.exists(os.path.join(shft_dir, "lora_manifest.json")):
            results["shft"] = run_eval_one("SHFT (Dynamic FMR+IRM+Top-k)", shft_dir, data_dir, tok, val_prompts)

    with open("exp_capability_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSaved exp_capability_benchmark.json")


if __name__ == "__main__":
    main()
