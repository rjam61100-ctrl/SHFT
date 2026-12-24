import os
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODEL_SNAP = os.path.expanduser(
    r"~\.cache\huggingface\hub\models--Qwen--Qwen3.5-4B-Base\snapshots\1001bb4d826a52d1f399e183466143f4da7b741b"
)


def compare(name, a, b):
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    diff = (af - bf).abs()
    cos = torch.dot(af, bf).item() / (af.norm().item() * bf.norm().item() + 1e-12)
    print(f"  {name:20s}: max_abs={diff.max().item():.5e}  mean_abs={diff.mean().item():.5e}  cos={cos:.8f}")
    return cos


def main():
    dump_dir = sys.argv[1] if len(sys.argv) > 1 else "qwen35_parity_dump"
    toks = np.fromfile(os.path.join(dump_dir, "tokens.bin"), dtype=np.uint32)
    m = len(toks)
    gpu_logits = torch.from_numpy(np.fromfile(os.path.join(dump_dir, "gpu_logits.bin"), dtype=np.float32).reshape(m, 248320))
    gpu_h_l0 = torch.from_numpy(np.fromfile(os.path.join(dump_dir, "gpu_h_after_l0.bin"), dtype=np.float32).reshape(m, 2560))
    gpu_h_l3 = torch.from_numpy(np.fromfile(os.path.join(dump_dir, "gpu_h_after_l3.bin"), dtype=np.float32).reshape(m, 2560))
    gpu_h_fin = torch.from_numpy(np.fromfile(os.path.join(dump_dir, "gpu_h_final.bin"), dtype=np.float32).reshape(m, 2560))

    print(f"Loading HF Qwen3.5-4B-Base (BF16 CPU) for 32-layer parity check (m={m} tokens)...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_SNAP, torch_dtype=torch.bfloat16, local_files_only=True)
    model.eval()

    inp = torch.from_numpy(toks.astype(np.int64)).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=inp, output_hidden_states=True)

    hs = out.hidden_states
    print("=== Qwen3.5-4B-Base 32-Layer Forward Parity (SHFT Vulkan vs HuggingFace Transformers) ===")
    c0 = compare("After L0 (DeltaNet)", hs[1][0], gpu_h_l0)
    c3 = compare("After L3 (FullAttn)", hs[4][0], gpu_h_l3)
    cf = compare("Final Norm (32L)", hs[-1][0], gpu_h_fin)
    cl = compare("32L Logits (248K)", out.logits[0], gpu_logits)

    hf_top1 = out.logits[0].argmax(dim=-1)
    gpu_top1 = gpu_logits.argmax(dim=-1)
    agree = (hf_top1 == gpu_top1).float().mean().item() * 100.0
    print(f"  Top-1 Next-Token Agreement: {agree:.1f}% ({int((hf_top1 == gpu_top1).sum())}/{m})")
    ok = (c0 > 0.999 and c3 > 0.999 and cl > 0.999)
    print(f"=== Parity Verdict: {'PASS!' if ok else 'CHECK NEEDED'} ===")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
