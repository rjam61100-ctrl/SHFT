import json
import math
import os
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_SNAP = os.path.expanduser(
    r"~\.cache\huggingface\hub\models--Qwen--Qwen3.5-4B-Base\snapshots\1001bb4d826a52d1f399e183466143f4da7b741b"
)

GEN_PROMPTS = [
    "人工知能のファインチューニングとは何ですか？1〜2文で簡潔に答えてください。",
    "りんご3個とみかん5個からみかん2個を食べ、りんご4個を買いました。合計何個ですか？",
]

KNOWLEDGE_MC = [
    {"q": "日本の首都はどこですか？", "choices": ["東京", "大阪", "京都", "名古屋"], "ans": 0},
    {"q": "水の化学式はどれですか？", "choices": ["CO2", "H2O", "O2", "NaCl"], "ans": 1},
    {"q": "太陽系で最も太陽に近い惑星はどれですか？", "choices": ["金星", "地球", "水星", "火星"], "ans": 2},
    {"q": "光合成で植物が吸収する気体はどれですか？", "choices": ["酸素", "二酸化炭素", "窒素", "水素"], "ans": 1},
    {"q": "プログラミング言語Pythonの作者は誰ですか？", "choices": ["Guido van Rossum", "Linus Torvalds", "James Gosling", "Bjarne Stroustrup"], "ans": 0},
    {"q": "日本の最高峰の山はどれですか？", "choices": ["北岳", "穂高岳", "富士山", "阿蘇山"], "ans": 2},
    {"q": "HTTPステータスコード404が意味するものはどれですか？", "choices": ["成功", "権限なし", "見つからない", "サーバーエラー"], "ans": 2},
    {"q": "「源氏物語」の作者は誰ですか？", "choices": ["清少納言", "紫式部", "和泉式部", "吉田兼好"], "ans": 1},
    {"q": "地球の大気中で最も割合が大きい気体はどれですか？", "choices": ["酸素", "二酸化炭素", "窒素", "アルゴン"], "ans": 2},
    {"q": "CPUの正式名称はどれですか？", "choices": ["Central Processing Unit", "Computer Power Unit", "Core Program Utility", "Central Print Unit"], "ans": 0},
    {"q": "血液を全身に送り出す臓器はどれですか？", "choices": ["肺", "肝臓", "心臓", "腎臓"], "ans": 2},
    {"q": "1キロバイト（SI単位）は何バイトですか？", "choices": ["100", "512", "1000", "10000"], "ans": 2},
]

REASONING_MC = [
    {"q": "1日は何秒ですか？", "choices": ["3600秒", "36000秒", "43200秒", "86400秒"], "ans": 3},
    {"q": "三角形の内角の和は何度ですか？", "choices": ["90度", "180度", "270度", "360度"], "ans": 1},
    {"q": "音の速さが最も速い媒質はどれですか？", "choices": ["真空", "空気", "水", "鉄"], "ans": 3},
    {"q": "15 × 6 はいくつですか？", "choices": ["75", "80", "90", "96"], "ans": 2},
    {"q": "時速60kmで2時間30分走ると何km進みますか？", "choices": ["120km", "140km", "150km", "180km"], "ans": 2},
    {"q": "1から10までの整数の合計はいくつですか？", "choices": ["45", "50", "55", "60"], "ans": 2},
    {"q": "2の8乗はいくつですか？", "choices": ["128", "256", "512", "1024"], "ans": 1},
    {"q": "AはBより背が高く、BはCより背が高い。最も低いのは誰ですか？", "choices": ["A", "B", "C", "判定不能"], "ans": 2},
]


def resolve_base_model_dir(adapter_dir):
    if adapter_dir:
        mp = os.path.join(adapter_dir, "lora_manifest.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                manifest = json.loads(f.read().replace("\\", "/"))
            md = manifest.get("model_dir", "")
            if md and os.path.isdir(md) and os.path.exists(os.path.join(md, "config.json")):
                return md
    return DEFAULT_MODEL_SNAP


def merge_shft_lora(model, out_dir):
    manifest_path = os.path.join(out_dir, "lora_manifest.json")
    weights_path = os.path.join(out_dir, "lora_weights.bin")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.loads(f.read().replace("\\", "/"))

    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    merged_cnt = 0
    with open(weights_path, "rb") as bf:
        for entry in manifest["layers"]:
            scale = float(entry["scale"])
            if entry["final_rank"] == 0 or not entry.get("adapters"):
                continue
            layer_mod = lm.layers[entry["layer"]]
            for ad in entry["adapters"]:
                r, in_d, out_d = int(ad["rank"]), int(ad["in_dim"]), int(ad["out_dim"])
                bf.seek(int(ad["a_off"]))
                A = torch.from_numpy(np.frombuffer(bf.read(r * in_d * 4), dtype=np.float32).copy()).view(r, in_d)
                bf.seek(int(ad["b_off"]))
                B = torch.from_numpy(np.frombuffer(bf.read(out_d * r * 4), dtype=np.float32).copy()).view(out_d, r)
                sub = layer_mod
                for part in ad["name"].split("."):
                    sub = getattr(sub, part)
                delta = (scale * (B @ A)).to(sub.weight.dtype)
                with torch.no_grad():
                    sub.weight.add_(delta)
                merged_cnt += 1
    return merged_cnt


def eval_val_metrics_hf(model, data_dir, max_samples=16):
    if os.path.isfile(data_dir):
        data_dir = os.path.dirname(data_dir)
    meta_path = os.path.join(data_dir, "dataset_meta.json")
    if not os.path.exists(meta_path):
        return 0.0, 0.0, 0.0, 0.0, 0
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    seq_len = int(meta["seq_len"])
    vi_p = os.path.join(data_dir, "val_in.bin")
    vt_p = os.path.join(data_dir, "val_tgt.bin")
    if not (os.path.exists(vi_p) and os.path.exists(vt_p)):
        return 0.0, 0.0, 0.0, 0.0, 0
    vi = np.fromfile(vi_p, dtype=np.uint32).reshape(-1, seq_len)[:max_samples]
    vt = np.fromfile(vt_p, dtype=np.uint32).reshape(-1, seq_len)[:max_samples]

    tot_loss, tot_tok = 0.0, 0
    top1_ok, top5_ok = 0, 0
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
        sel_logits = logits[vm]
        sel_tgt = tgt[vm]
        tot_loss += torch.nn.functional.cross_entropy(sel_logits, sel_tgt, reduction="sum").item()
        n = int(sel_tgt.numel())
        tot_tok += n
        top5 = torch.topk(sel_logits, k=5, dim=-1).indices
        top1_ok += int((top5[:, 0] == sel_tgt).sum().item())
        top5_ok += int((top5 == sel_tgt.unsqueeze(-1)).any(dim=-1).sum().item())

    if tot_tok == 0:
        return 0.0, 0.0, 0.0, 0.0, 0
    avg_loss = tot_loss / tot_tok
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl, (top1_ok / tot_tok) * 100.0, (top5_ok / tot_tok) * 100.0, tot_tok


def score_mc(model, tok, questions):
    correct = 0
    for item in questions:
        prompt = f"<|im_start|>user\n{item['q']}<|im_end|>\n<|im_start|>assistant\n答え："
        p_ids = tok.encode(prompt, add_special_tokens=False)
        scores = []
        for ch in item["choices"]:
            c_ids = tok.encode(ch, add_special_tokens=False)
            full = torch.tensor([p_ids + c_ids], dtype=torch.long)
            with torch.no_grad():
                logits = model(full).logits[0]
            logp = torch.log_softmax(logits[len(p_ids) - 1 : -1].float(), dim=-1)
            ll = sum(logp[i, c_ids[i]].item() for i in range(len(c_ids)))
            scores.append(ll / max(1, len(c_ids)))
        if int(np.argmax(scores)) == item["ans"]:
            correct += 1
    return correct, len(questions)


def generate_samples(model, tok, prompts, max_new_tokens=48):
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
        gen_ids = out_ids[0][inp["input_ids"].shape[1] :]
        stopped_clean = any(int(x) in stop_ids for x in gen_ids)
        gen = tok.decode(gen_ids, skip_special_tokens=True).strip()
        outs.append({"prompt": p, "response": gen, "tokens": int(len(gen_ids)), "stopped_clean": stopped_clean})
    return outs


def eval_loaded_model(label, model, tok, data_dir, merged=0):
    print(f"Evaluating [{label}] ...", flush=True)
    vl, vp, top1, top5, n_tok = eval_val_metrics_hf(model, data_dir, max_samples=16)
    k_ok, k_tot = score_mc(model, tok, KNOWLEDGE_MC)
    r_ok, r_tot = score_mc(model, tok, REASONING_MC)
    gens = generate_samples(model, tok, GEN_PROMPTS, max_new_tokens=48)
    clean_stop = sum(1 for g in gens if g["stopped_clean"])
    avg_len = float(np.mean([g["tokens"] for g in gens])) if gens else 0.0
    tot_ok = k_ok + r_ok
    tot_q = k_tot + r_tot
    return {
        "label": label,
        "merged_adapters": merged,
        "hf_val_loss": vl,
        "hf_val_ppl": vp,
        "val_tokens": n_tok,
        "top1_acc_pct": top1,
        "top5_acc_pct": top5,
        "knowledge_correct": k_ok,
        "knowledge_total": k_tot,
        "knowledge_acc_pct": (k_ok / max(1, k_tot)) * 100.0,
        "reasoning_correct": r_ok,
        "reasoning_total": r_tot,
        "reasoning_acc_pct": (r_ok / max(1, r_tot)) * 100.0,
        "mc_correct": tot_ok,
        "mc_total": tot_q,
        "mc_acc_pct": (tot_ok / max(1, tot_q)) * 100.0,
        "clean_stop_count": clean_stop,
        "total_prompts": len(gens),
        "avg_gen_tokens": avg_len,
        "generations": gens,
    }


def main():
    lora_dir = sys.argv[1] if len(sys.argv) > 1 else "exp_lora_2048"
    shft_dir = sys.argv[2] if len(sys.argv) > 2 else "exp_shft_2048"
    data_dir = sys.argv[3] if len(sys.argv) > 3 else "data_qwen35"

    base_dir = resolve_base_model_dir(shft_dir)
    print(f"Loading base model ONCE from {base_dir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, local_files_only=True)
    model.eval()

    results = {}
    results["base"] = eval_loaded_model("ベースモデル", model, tok, data_dir, merged=0)

    # Merge SHFT adapters in-place (ZERO second model load -> 2x faster!)
    if os.path.exists(os.path.join(shft_dir, "lora_manifest.json")):
        merged = merge_shft_lora(model, shft_dir)
        results["trained"] = eval_loaded_model("SHFT チューニング済み", model, tok, data_dir, merged=merged)

    with open("exp_capability_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Saved exp_capability_benchmark.json", flush=True)


if __name__ == "__main__":
    main()
