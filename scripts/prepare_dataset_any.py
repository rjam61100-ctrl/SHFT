import json
import os
import sys
import numpy as np
from transformers import AutoTokenizer

IGNORE_INDEX = 0xFFFFFFFF


def extract_pair(obj):
    if isinstance(obj, dict):
        msgs = obj.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 2:
            u = next((m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"), "")
            a = next((m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"), "")
            if u and a:
                return str(u), str(a)
        if "user" in obj and "assistant" in obj:
            return str(obj["user"]), str(obj["assistant"])
        if "instruction" in obj and "output" in obj:
            inp = f"\n{obj['input']}" if obj.get("input") else ""
            return f"{obj['instruction']}{inp}", str(obj["output"])
        if "prompt" in obj and ("completion" in obj or "response" in obj):
            return str(obj["prompt"]), str(obj.get("completion", obj.get("response", "")))
        if "question" in obj and "answer" in obj:
            return str(obj["question"]), str(obj["answer"])
        if "text" in obj:
            return "", str(obj["text"])
    return None


def load_records(path):
    records = []
    if path.lower().endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    else:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            for k in ("data", "samples", "items", "records"):
                if isinstance(data.get(k), list):
                    records = data[k]
                    break
            if not records:
                records = [data]
    return records


def main():
    if len(sys.argv) < 6:
        print("Usage: prepare_dataset_any.py <json_or_jsonl> <model_dir> <out_dir> <seq_len> <num_train> [num_val]")
        sys.exit(2)

    src_path = sys.argv[1]
    model_dir = sys.argv[2]
    out_dir = sys.argv[3]
    seq_len = int(sys.argv[4])
    num_train = int(sys.argv[5])
    num_val = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading tokenizer from {model_dir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248044

    records = load_records(src_path)
    pairs = []
    for r in records:
        p = extract_pair(r)
        if p is not None and (p[0] or p[1]):
            pairs.append(p)

    if not pairs:
        print(f"ERROR: No usable prompt/assistant pairs found in {src_path}", file=sys.stderr)
        sys.exit(1)

    encoded = []
    for user_text, asst_text in pairs:
        if user_text:
            prompt_str = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
            answer_str = f"{asst_text}<|im_end|>\n"
            p_ids = tok.encode(prompt_str, add_special_tokens=False)
            a_ids = tok.encode(answer_str, add_special_tokens=False)
            full_ids = (p_ids + a_ids)[: seq_len + 1]
            prompt_mask_len = max(0, len(p_ids) - 1)
        else:
            full_ids = tok.encode(asst_text, add_special_tokens=False)[: seq_len + 1]
            prompt_mask_len = 0

        if len(full_ids) < 4:
            continue

        inp = full_ids[:-1]
        tgt = full_ids[1:]
        masked = [IGNORE_INDEX if i < prompt_mask_len else tgt[i] for i in range(len(tgt))]
        pad = seq_len - len(inp)
        if pad > 0:
            inp = inp + [eos_id] * pad
            masked = masked + [IGNORE_INDEX] * pad
        encoded.append((inp, masked, user_text, asst_text))

    if not encoded:
        print("ERROR: All samples were empty after tokenization.", file=sys.stderr)
        sys.exit(1)

    total = len(encoded)
    if total == 1:
        train_enc = encoded
        val_enc = encoded
    else:
        n_val = min(num_val, max(1, total // 5))
        n_tr = min(num_train, total - n_val)
        if n_tr < 1:
            n_tr = 1
        train_enc = encoded[:n_tr]
        val_enc = encoded[n_tr : n_tr + n_val]

    train_in = np.array([x[0] for x in train_enc], dtype=np.uint32)
    train_tgt = np.array([x[1] for x in train_enc], dtype=np.uint32)
    val_in = np.array([x[0] for x in val_enc], dtype=np.uint32)
    val_tgt = np.array([x[1] for x in val_enc], dtype=np.uint32)

    train_in.tofile(os.path.join(out_dir, "train_in.bin"))
    train_tgt.tofile(os.path.join(out_dir, "train_tgt.bin"))
    val_in.tofile(os.path.join(out_dir, "val_in.bin"))
    val_tgt.tofile(os.path.join(out_dir, "val_tgt.bin"))

    meta = {
        "source": src_path,
        "seq_len": seq_len,
        "num_train": len(train_enc),
        "num_val": len(val_enc),
        "active_train_tokens": int((train_tgt != IGNORE_INDEX).sum()),
        "active_val_tokens": int((val_tgt != IGNORE_INDEX).sum()),
    }
    with open(os.path.join(out_dir, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "val_samples.json"), "w", encoding="utf-8") as f:
        json.dump([{"user": x[2], "assistant": x[3]} for x in val_enc], f, ensure_ascii=False, indent=2)

    print(f"Prepared {len(train_enc)} train / {len(val_enc)} val (seq_len={seq_len}) in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
