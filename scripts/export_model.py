import argparse
import json
import os
import shutil
import subprocess
import sys
import numpy as np
import torch
from safetensors.torch import save_file

NAME_MAP_GGUF = {
    "linear_attn.out_proj": "blk.{l}.ssm_out.weight",
    "self_attn.o_proj": "blk.{l}.attn_output.weight",
    "mlp.gate_proj": "blk.{l}.ffn_gate.weight",
    "mlp.up_proj": "blk.{l}.ffn_up.weight",
    "mlp.down_proj": "blk.{l}.ffn_down.weight",
}


def load_manifest_and_deltas(source_dir):
    manifest_path = os.path.join(source_dir, "lora_manifest.json")
    weights_path = os.path.join(source_dir, "lora_weights.bin")
    if not os.path.exists(manifest_path) or not os.path.exists(weights_path):
        raise FileNotFoundError(f"lora_manifest.json / lora_weights.bin が見つかりません: {source_dir}")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.loads(f.read().replace("\\", "/"))

    deltas = {}  # (layer, name) -> (scale, A[r,in], B[out,r])
    with open(weights_path, "rb") as bf:
        for entry in manifest["layers"]:
            l = entry["layer"]
            scale = float(entry["scale"])
            if entry["final_rank"] == 0 or not entry.get("adapters"):
                continue
            for ad in entry["adapters"]:
                r, in_d, out_d = int(ad["rank"]), int(ad["in_dim"]), int(ad["out_dim"])
                bf.seek(int(ad["a_off"]))
                A = np.frombuffer(bf.read(r * in_d * 4), dtype=np.float32).copy().reshape(r, in_d)
                bf.seek(int(ad["b_off"]))
                B = np.frombuffer(bf.read(out_d * r * 4), dtype=np.float32).copy().reshape(out_d, r)
                deltas[(l, ad["name"])] = (scale, A, B)
    return manifest, deltas


def export_lora_safetensors(source_dir, export_dir):
    manifest, deltas = load_manifest_and_deltas(source_dir)
    tensors = {}
    for (l, name), (scale, A, B) in deltas.items():
        prefix = f"base_model.model.model.language_model.layers.{l}.{name}"
        tensors[f"{prefix}.lora_A.weight"] = torch.from_numpy(A.copy())
        tensors[f"{prefix}.lora_B.weight"] = torch.from_numpy(B.copy())

    out_st = os.path.join(export_dir, "adapter_model.safetensors")
    save_file(tensors, out_st)

    r_max = int(manifest.get("lora_r_max", 16))
    alpha = float(manifest.get("lora_alpha", 32.0))
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": r_max,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["out_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "base_model_name_or_path": manifest.get("model_dir", ""),
    }
    with open(os.path.join(export_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    size_mb = os.path.getsize(out_st) / (1024 * 1024)
    print(f"EXPORT_OK path={out_st} size_mb={size_mb:.2f}", flush=True)
    return out_st


def export_merged_safetensors(source_dir, export_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest, deltas = load_manifest_and_deltas(source_dir)
    model_dir = manifest.get("model_dir", "")
    if not model_dir or not os.path.isdir(model_dir):
        raise FileNotFoundError(f"ベース Safetensors フォルダが見つかりません: {model_dir}")

    print(f"Loading base model from {model_dir} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, local_files_only=True)
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    for (l, name), (scale, A, B) in deltas.items():
        sub = lm.layers[l]
        for part in name.split("."):
            sub = getattr(sub, part)
        d = (scale * (torch.from_numpy(B) @ torch.from_numpy(A))).to(sub.weight.dtype)
        with torch.no_grad():
            sub.weight.add_(d)

    out_dir = os.path.join(export_dir, "merged_safetensors")
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    try:
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        tok.save_pretrained(out_dir)
    except Exception:
        pass
    print(f"EXPORT_OK path={out_dir} merged={len(deltas)}", flush=True)
    return out_dir


def find_base_gguf(explicit_path, source_dir, model_dir=""):
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    candidates = [
        os.path.join(source_dir, "base.gguf"),
        os.path.expanduser(r"~\Downloads\Qwen3.5-4B-BF16.gguf"),
    ]
    if model_dir and os.path.isdir(model_dir):
        try:
            for fn in sorted(os.listdir(model_dir)):
                if fn.lower().endswith(".gguf"):
                    candidates.append(os.path.join(model_dir, fn))
        except OSError:
            pass
    dl_dir = os.path.expanduser(r"~\Downloads")
    if os.path.isdir(dl_dir):
        try:
            for fn in sorted(os.listdir(dl_dir)):
                low = fn.lower()
                if low.endswith(".gguf") and ("qwen3.5" in low or "qwen3_5" in low) and "4b" in low:
                    candidates.append(os.path.join(dl_dir, fn))
        except OSError:
            pass
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def bf16_bytes_to_f32(arr_u16):
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr_f32):
    u = arr_f32.view(np.uint32)
    # Round-to-nearest-even
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype(np.uint16)


def copy_gguf_metadata(reader, writer):
    from gguf import GGUFValueType

    for key, field in reader.fields.items():
        if key.startswith("GGUF."):
            continue
        vtype = field.types[0]
        if vtype == GGUFValueType.ARRAY:
            sub_type = field.types[1]
            vals = []
            for p_idx in field.data:
                part = field.parts[p_idx]
                if sub_type == GGUFValueType.STRING:
                    vals.append(bytes(part).decode("utf-8"))
                elif sub_type in (
                    GGUFValueType.UINT8, GGUFValueType.INT8,
                    GGUFValueType.UINT16, GGUFValueType.INT16,
                    GGUFValueType.UINT32, GGUFValueType.INT32,
                    GGUFValueType.UINT64, GGUFValueType.INT64,
                    GGUFValueType.FLOAT32, GGUFValueType.FLOAT64,
                    GGUFValueType.BOOL,
                ):
                    vals.append(part.tolist()[0])
            writer.add_array(key, vals)
        elif vtype == GGUFValueType.STRING:
            val = bytes(field.parts[field.data[-1]]).decode("utf-8")
            writer.add_string(key, val)
        elif vtype == GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.UINT8:
            writer.add_uint8(key, int(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.INT8:
            writer.add_int8(key, int(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.UINT16:
            writer.add_uint16(key, int(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.INT16:
            writer.add_int16(key, int(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.UINT64:
            writer.add_uint64(key, int(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.INT64:
            writer.add_int64(key, int(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[field.data[-1]][0]))
        elif vtype == GGUFValueType.FLOAT64:
            writer.add_float64(key, float(field.parts[field.data[-1]][0]))


def export_gguf(source_dir, export_dir, quant, base_gguf):
    from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

    manifest, deltas = load_manifest_and_deltas(source_dir)
    base_path = find_base_gguf(base_gguf, source_dir, manifest.get("model_dir", ""))
    if not base_path:
        raise FileNotFoundError(
            "ベース GGUF ファイル（例: Qwen3.5-4B-BF16.gguf）が見つかりません。"
            "~/Downloads/Qwen3.5-4B-BF16.gguf を配置するか、--base-gguf で指定してください。\n"
            "ベース GGUF がない場合は、エクスポート形式で「PEFT Safetensors」または「マージ済み Safetensors」を選択するとそのまま書き出せます。"
        )
    gguf_deltas = {}
    for (l, name), (scale, A, B) in deltas.items():
        if name in NAME_MAP_GGUF:
            gguf_deltas[NAME_MAP_GGUF[name].format(l=l)] = (scale, A, B)

    print(f"Merging {len(gguf_deltas)} SHFT LoRA adapters into {base_path} ...", flush=True)
    reader = GGUFReader(base_path)
    arch_field = reader.fields.get("general.architecture")
    arch = bytes(arch_field.parts[arch_field.data[-1]]).decode("utf-8") if arch_field else "qwen35"

    merged_bf16 = os.path.join(export_dir, "_tmp_merged_bf16.gguf")
    writer = GGUFWriter(merged_bf16, arch)
    copy_gguf_metadata(reader, writer)

    for t in reader.tensors:
        raw_bytes = t.data.tobytes()
        if t.name in gguf_deltas:
            scale, A, B = gguf_deltas[t.name]
            out_d, in_d = B.shape[0], A.shape[1]
            if t.tensor_type == GGMLQuantizationType.BF16:
                w_u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(out_d, in_d)
                w_f32 = bf16_bytes_to_f32(w_u16).copy()
                w_f32 += (scale * (B @ A)).astype(np.float32)
                w_out = f32_to_bf16_u16(w_f32)
                writer.add_tensor(t.name, w_out.view(np.uint8).reshape(out_d, in_d * 2), raw_dtype=GGMLQuantizationType.BF16)
            elif t.tensor_type == GGMLQuantizationType.F16:
                w_f32 = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(out_d, in_d).copy()
                w_f32 += (scale * (B @ A)).astype(np.float32)
                writer.add_tensor(t.name, w_f32.astype(np.float16), raw_dtype=GGMLQuantizationType.F16)
            elif t.tensor_type == GGMLQuantizationType.F32:
                w_f32 = np.frombuffer(raw_bytes, dtype=np.float32).reshape(out_d, in_d).copy()
                w_f32 += (scale * (B @ A)).astype(np.float32)
                writer.add_tensor(t.name, w_f32, raw_dtype=GGMLQuantizationType.F32)
            else:
                raise RuntimeError(f"Unsupported base tensor dtype for merge: {t.name} ({t.tensor_type.name})")
        else:
            # Copy untouched tensor bytes faithfully using GGUF shape order
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    q_upper = quant.upper()
    out_gguf = os.path.join(export_dir, f"model-{q_upper}.gguf")

    if q_upper == "BF16":
        if os.path.exists(out_gguf):
            os.remove(out_gguf)
        os.rename(merged_bf16, out_gguf)
    else:
        qbin = shutil.which("llama-quantize") or shutil.which("llama-quantize.exe")
        if not qbin:
            if os.path.exists(out_gguf):
                os.remove(out_gguf)
            os.rename(merged_bf16, out_gguf)
            raise RuntimeError("llama-quantize が見つからないため BF16 のみ出力しました。")
        print(f"Quantizing to {q_upper} using {qbin} ...", flush=True)
        res = subprocess.run([qbin, merged_bf16, out_gguf, q_upper], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"llama-quantize failed:\n{res.stderr}\n{res.stdout}")
        if os.path.exists(merged_bf16):
            os.remove(merged_bf16)

    size_mb = os.path.getsize(out_gguf) / (1024 * 1024)
    print(f"EXPORT_OK path={out_gguf} size_mb={size_mb:.2f}", flush=True)
    return out_gguf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--format", required=True, choices=["gguf", "safetensors"])
    ap.add_argument("--quant", required=True)
    ap.add_argument("--base-gguf", default="")
    args = ap.parse_args()

    export_dir = os.path.join(args.source, "export")
    os.makedirs(export_dir, exist_ok=True)

    if args.format == "safetensors":
        if args.quant == "LoRA_FP32":
            export_lora_safetensors(args.source, export_dir)
        else:
            export_merged_safetensors(args.source, export_dir)
    else:
        export_gguf(args.source, export_dir, args.quant, args.base_gguf)


if __name__ == "__main__":
    main()
