import json
import os
import sys
import numpy as np
from transformers import AutoTokenizer

MODEL_SNAP = os.path.expanduser(
    r"~\.cache\huggingface\hub\models--Qwen--Qwen3.5-4B-Base\snapshots\1001bb4d826a52d1f399e183466143f4da7b741b"
)
DATASET_PATH = os.path.expanduser(
    r"~\.cache\huggingface\hub\datasets--Takenoko12345678--Japanese-SFT-Qwen3.8-27B-10K\snapshots\464c4f50bd3c2b25082dd76d55122df4df3ea30f\train.jsonl"
)

IGNORE_INDEX = 0xFFFFFFFF  # uint32 sentinel for masked prompt/pad tokens


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "data_qwen35"
    seq_len = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    num_train = int(sys.argv[3]) if len(sys.argv) > 3 else 192
    num_val = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading tokenizer from {MODEL_SNAP} ...")
    tok = AutoTokenizer.from_pretrained(MODEL_SNAP, local_files_only=True)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248044
    im_start = "<|im_start|>"
    im_end = "<|im_end|>"

    train_in, train_tgt = [], []
    val_in, val_tgt = [], []
    val_texts = []
    skipped = 0

    with open(DATASET_PATH, encoding="utf-8") as f:
        for line in f:
            if len(train_in) >= num_train and len(val_in) >= num_val:
                break
            obj = json.loads(line)
            msgs = obj.get("messages", [])
            if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
                continue

            prompt_str = f"{im_start}user\n{msgs[0]['content']}{im_end}\n{im_start}assistant\n"
            answer_str = f"{msgs[1]['content']}{im_end}\n"

            prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
            answer_ids = tok.encode(answer_str, add_special_tokens=False)

            # Filter samples that have clean user + assistant content fitting nicely in seq_len
            if len(prompt_ids) < 8 or len(prompt_ids) > seq_len - 64 or len(answer_ids) < 32:
                skipped += 1
                continue

            full_ids = (prompt_ids + answer_ids)[: seq_len + 1]
            # Input = full_ids[:-1], Target = full_ids[1:] with prompt positions masked!
            inp = full_ids[:-1]
            tgt = full_ids[1:]

            prompt_mask_len = max(0, len(prompt_ids) - 1)
            masked_tgt = [
                IGNORE_INDEX if i < prompt_mask_len else tgt[i]
                for i in range(len(tgt))
            ]

            # Pad to exact seq_len (multiple of 64/128)
            pad_needed = seq_len - len(inp)
            if pad_needed > 0:
                inp = inp + [eos_id] * pad_needed
                masked_tgt = masked_tgt + [IGNORE_INDEX] * pad_needed

            if len(train_in) < num_train:
                train_in.append(inp)
                train_tgt.append(masked_tgt)
            else:
                val_in.append(inp)
                val_tgt.append(masked_tgt)
                val_texts.append({
                    "user": msgs[0]["content"],
                    "assistant": msgs[1]["content"],
                    "prompt_str": prompt_str,
                })

    train_in_arr = np.array(train_in, dtype=np.uint32)
    train_tgt_arr = np.array(train_tgt, dtype=np.uint32)
    val_in_arr = np.array(val_in, dtype=np.uint32)
    val_tgt_arr = np.array(val_tgt, dtype=np.uint32)

    train_in_arr.tofile(os.path.join(out_dir, "train_in.bin"))
    train_tgt_arr.tofile(os.path.join(out_dir, "train_tgt.bin"))
    val_in_arr.tofile(os.path.join(out_dir, "val_in.bin"))
    val_tgt_arr.tofile(os.path.join(out_dir, "val_tgt.bin"))

    active_train_toks = int((train_tgt_arr != IGNORE_INDEX).sum())
    active_val_toks = int((val_tgt_arr != IGNORE_INDEX).sum())

    meta = {
        "model_snapshot": MODEL_SNAP,
        "dataset": "Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K",
        "seq_len": seq_len,
        "num_train": len(train_in),
        "num_val": len(val_in),
        "active_train_tokens": active_train_toks,
        "active_val_tokens": active_val_toks,
        "eos_token_id": eos_id,
    }
    with open(os.path.join(out_dir, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "val_samples.json"), "w", encoding="utf-8") as f:
        json.dump(val_texts, f, ensure_ascii=False, indent=2)

    print(f"Prepared dataset in {out_dir}:")
    print(f"  Train: {len(train_in)} samples x {seq_len} seq_len ({active_train_toks} supervised assistant tokens)")
    print(f"  Val:   {len(val_in)} samples x {seq_len} seq_len ({active_val_toks} supervised assistant tokens)")
    print(f"  Skipped: {skipped}")


if __name__ == "__main__":
    main()
