import json
import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_f32(path, shape):
    arr = np.fromfile(path, dtype=np.float32).reshape(shape)
    return torch.from_numpy(arr.copy())


def load_u32(path, shape):
    arr = np.fromfile(path, dtype=np.uint32).reshape(shape)
    return torch.from_numpy(arr.astype(np.int64))


def rms_norm(x, w, eps):
    # x: [T, C], w: [C]
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rstd * w


def apply_rope(x, seq_len, head_dim, theta):
    # x: [T, H*D]
    T, C = x.shape
    H = C // head_dim
    half = head_dim // 2
    x_h = x.view(T, H, head_dim)
    pos = (torch.arange(T, dtype=torch.float32) % seq_len).unsqueeze(1)  # [T, 1]
    d = torch.arange(half, dtype=torch.float32)
    inv_freq = theta ** (-2.0 * d / head_dim)
    angles = pos * inv_freq.unsqueeze(0)  # [T, half]
    cs = torch.cos(angles).unsqueeze(1)
    sn = torch.sin(angles).unsqueeze(1)
    x0 = x_h[..., :half]
    x1 = x_h[..., half:]
    y0 = x0 * cs - x1 * sn
    y1 = x0 * sn + x1 * cs
    return torch.cat([y0, y1], dim=-1).view(T, C)


def gqa_attention(q, k, v, B, S, H, H_kv, D):
    # q: [B*S, H*D], k/v: [B*S, H_kv*D]
    q = q.view(B, S, H, D).transpose(1, 2)       # [B, H, S, D]
    k = k.view(B, S, H_kv, D).transpose(1, 2)    # [B, H_kv, S, D]
    v = v.view(B, S, H_kv, D).transpose(1, 2)
    rep = H // H_kv
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)                 # [B, H, S, D]
    return out.transpose(1, 2).contiguous().view(B * S, H * D)


def compare(name, a, b, tol=1e-3):
    a_f = a.detach().float().view(-1)
    b_f = b.detach().float().view(-1)
    diff = (a_f - b_f).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    denom = (a_f.norm() * b_f.norm()).item()
    cos = (torch.dot(a_f, b_f).item() / denom) if denom > 1e-12 else 1.0
    ok = max_diff <= tol and cos >= 0.9999
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name:24s} max_abs={max_diff:.6e}  mean_abs={mean_diff:.6e}  cos={cos:.8f}")
    return ok


def verify_end_to_end(dump_dir):
    print(f"=== PyTorch End-to-End Numerical Verification ({dump_dir}) ===")
    with open(os.path.join(dump_dir, "meta.json")) as f:
        meta = json.load(f)

    N = meta["num_layers"]
    C = meta["hidden_size"]
    I = meta["intermediate_size"]
    H = meta["num_heads"]
    H_kv = meta["num_kv_heads"]
    D = meta["head_dim"]
    V = meta["vocab_size"]
    S = meta["seq_len"]
    B = meta["batch_size"]
    T = B * S
    R = meta["lora_rank"]
    scale = meta["lora_alpha"] / R
    K_acc = meta["grad_accum_steps"]
    num_steps = meta["num_opt_steps"]
    Q_dim = H * D
    KV_dim = H_kv * D

    embed = load_f32(os.path.join(dump_dir, "embed.bin"), (V, C))
    final_norm = load_f32(os.path.join(dump_dir, "final_norm.bin"), (C,))
    lm_head = load_f32(os.path.join(dump_dir, "lm_head.bin"), (V, C))

    layers = []
    lora_params = []
    for l in range(N):
        p = os.path.join(dump_dir, f"l{l}_")
        ly = {
            "norm1": load_f32(p + "norm1.bin", (C,)),
            "wq": load_f32(p + "wq.bin", (Q_dim, C)),
            "wk": load_f32(p + "wk.bin", (KV_dim, C)),
            "wv": load_f32(p + "wv.bin", (KV_dim, C)),
            "wo": load_f32(p + "wo.bin", (C, Q_dim)),
            "norm2": load_f32(p + "norm2.bin", (C,)),
            "wgate": load_f32(p + "wgate.bin", (I, C)),
            "wup": load_f32(p + "wup.bin", (I, C)),
            "wdown": load_f32(p + "wdown.bin", (C, I)),
        }
        for name, shape in [
            ("aq", (R, C)), ("bq", (Q_dim, R)),
            ("av", (R, C)), ("bv", (KV_dim, R)),
            ("ao", (R, Q_dim)), ("bo", (C, R)),
            ("ag", (R, C)), ("bg", (I, R)),
            ("au", (R, C)), ("bu", (I, R)),
            ("ad", (R, I)), ("bd", (C, R)),
        ]:
            t = nn.Parameter(load_f32(p + f"{name}.bin", shape))
            ly[name] = t
            lora_params.append(t)
        layers.append(ly)

    opt = torch.optim.AdamW(
        lora_params,
        lr=meta["lr"],
        betas=(meta["beta1"], meta["beta2"]),
        eps=meta["eps"],
        weight_decay=meta["weight_decay"],
    )

    gpu_losses = load_f32(os.path.join(dump_dir, "gpu_losses.bin"), (num_steps,))
    gpu_gnorms = load_f32(os.path.join(dump_dir, "gpu_gnorms.bin"), (num_steps,))
    all_ok = True

    for step in range(num_steps):
        opt.zero_grad()
        loss_acc = 0.0
        for k in range(K_acc):
            idx = step * K_acc + k
            inp = load_u32(os.path.join(dump_dir, f"in_{idx}.bin"), (T,))
            tgt = load_u32(os.path.join(dump_dir, f"tgt_{idx}.bin"), (T,))

            x = embed[inp]
            for l in range(N):
                ly = layers[l]
                xn1 = rms_norm(x, ly["norm1"], meta["rms_norm_eps"])
                q = F.linear(xn1, ly["wq"]) + scale * F.linear(F.linear(xn1, ly["aq"]), ly["bq"])
                k_t = F.linear(xn1, ly["wk"])
                v = F.linear(xn1, ly["wv"]) + scale * F.linear(F.linear(xn1, ly["av"]), ly["bv"])
                q = apply_rope(q, S, D, meta["rope_theta"])
                k_t = apply_rope(k_t, S, D, meta["rope_theta"])
                attn = gqa_attention(q, k_t, v, B, S, H, H_kv, D)
                x_mid = x + F.linear(attn, ly["wo"]) + scale * F.linear(F.linear(attn, ly["ao"]), ly["bo"])

                xn2 = rms_norm(x_mid, ly["norm2"], meta["rms_norm_eps"])
                gate = F.linear(xn2, ly["wgate"]) + scale * F.linear(F.linear(xn2, ly["ag"]), ly["bg"])
                up = F.linear(xn2, ly["wup"]) + scale * F.linear(F.linear(xn2, ly["au"]), ly["bu"])
                swi = F.silu(gate) * up
                x = x_mid + F.linear(swi, ly["wdown"]) + scale * F.linear(F.linear(swi, ly["ad"]), ly["bd"])

            xf = rms_norm(x, final_norm, meta["rms_norm_eps"])
            logits = F.linear(xf, lm_head)
            if step == 0 and k == 0:
                gpu_logits = load_f32(os.path.join(dump_dir, "gpu_logits_0.bin"), (T, V))
                all_ok &= compare("Step0 Logits", logits, gpu_logits, tol=5e-3)

            loss = F.cross_entropy(logits, tgt)
            loss.backward()
            loss_acc += loss.item()

        avg_loss = loss_acc / K_acc

        if step == 0:
            # Check raw accumulated gradients before scaling/clipping
            all_ok &= compare("Step0 L0 dA_q", layers[0]["aq"].grad, load_f32(os.path.join(dump_dir, "gpu_l0_dq_A.bin"), (R, C)), tol=5e-3)
            all_ok &= compare("Step0 L0 dB_q", layers[0]["bq"].grad, load_f32(os.path.join(dump_dir, "gpu_l0_dq_B.bin"), (Q_dim, R)), tol=5e-3)
            all_ok &= compare("Step0 L0 dA_down", layers[0]["ad"].grad, load_f32(os.path.join(dump_dir, "gpu_l0_ddown_A.bin"), (R, I)), tol=5e-3)
            all_ok &= compare("Step0 L0 dB_down", layers[0]["bd"].grad, load_f32(os.path.join(dump_dir, "gpu_l0_ddown_B.bin"), (C, R)), tol=5e-3)

        # Average accumulated gradients & clip global norm exactly like SHFT
        for p in lora_params:
            p.grad.mul_(1.0 / K_acc)
        gnorm = torch.nn.utils.clip_grad_norm_(lora_params, meta["max_grad_norm"]).item()
        opt.step()

        l_err = abs(avg_loss - gpu_losses[step].item())
        g_err = abs(gnorm - gpu_gnorms[step].item())
        ok_step = (l_err < 1e-3) and (g_err < 5e-3)
        all_ok &= ok_step
        print(f"  [{'PASS' if ok_step else 'FAIL'}] Step {step+1}: PyTorch loss={avg_loss:.6f} vs GPU={gpu_losses[step]:.6f} (diff={l_err:.2e}) | gnorm={gnorm:.5f} vs GPU={gpu_gnorms[step]:.5f} (diff={g_err:.2e})")

    # Compare final updated LoRA weights after 3 AdamW steps
    for l in ([0, N - 1] if N > 1 else [0]):
        for name, shape in [("aq", (R, C)), ("bq", (Q_dim, R)), ("ao", (R, Q_dim)), ("bo", (C, R)), ("ad", (R, I)), ("bd", (C, R))]:
            gpu_p = load_f32(os.path.join(dump_dir, f"gpu_final_l{l}_{name}.bin"), shape)
            all_ok &= compare(f"Final L{l} {name}", layers[l][name], gpu_p, tol=2e-3)

    print(f"=== End-to-End Parity Result: {'ALL PASSED!' if all_ok else 'FAILED'} ===\n")
    return all_ok


def verify_real_mlp(safetensors_path, dump_dir):
    from safetensors.torch import safe_open
    print(f"=== PyTorch Real Model BF16 Layer-0 MLP Verification ({safetensors_path}) ===")
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        wg = f.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight").float()
        wu = f.get_tensor("model.language_model.layers.0.mlp.up_proj.weight").float()
        wd = f.get_tensor("model.language_model.layers.0.mlp.down_proj.weight").float()

    I, C = wg.shape
    T, R = 64, 16
    scale = 16.0 / R

    x = load_f32(os.path.join(dump_dir, "real_x.bin"), (T, C)).requires_grad_(True)
    tgt = load_f32(os.path.join(dump_dir, "real_tgt.bin"), (T, C))
    ad = nn.Parameter(load_f32(os.path.join(dump_dir, "real_ad.bin"), (R, I)))
    bd = nn.Parameter(load_f32(os.path.join(dump_dir, "real_bd.bin"), (C, R)))

    gate = F.linear(x, wg)
    up = F.linear(x, wu)
    swi = F.silu(gate) * up
    out = F.linear(swi, wd) + scale * F.linear(F.linear(swi, ad), bd)
    loss = 0.5 * F.mse_loss(out, tgt)
    loss.backward()

    gpu_out = load_f32(os.path.join(dump_dir, "real_gpu_out.bin"), (T, C))
    gpu_dx = load_f32(os.path.join(dump_dir, "real_gpu_dx.bin"), (T, C))
    gpu_dad = load_f32(os.path.join(dump_dir, "real_gpu_dad.bin"), (R, I))
    gpu_dbd = load_f32(os.path.join(dump_dir, "real_gpu_dbd.bin"), (C, R))
    gpu_loss = load_f32(os.path.join(dump_dir, "real_gpu_loss.bin"), (1,)).item()

    ok = True
    ok &= compare("RealMLP Forward Out", out, gpu_out, tol=5e-3)
    ok &= compare("RealMLP Input dX", x.grad, gpu_dx, tol=5e-3)
    ok &= compare("RealMLP LoRA dA_down", ad.grad, gpu_dad, tol=5e-3)
    ok &= compare("RealMLP LoRA dB_down", bd.grad, gpu_dbd, tol=5e-3)
    l_err = abs(loss.item() - gpu_loss)
    ok &= (l_err < 1e-4)
    print(f"  [{'PASS' if l_err < 1e-4 else 'FAIL'}] RealMLP MSE Loss: PyTorch={loss.item():.6f} vs GPU={gpu_loss:.6f} (diff={l_err:.2e})")
    print(f"=== Real Model BF16 MLP Parity Result: {'ALL PASSED!' if ok else 'FAILED'} ===\n")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "e2e"
    ok = True
    if mode in ("e2e", "all"):
        ok &= verify_end_to_end(sys.argv[2] if len(sys.argv) > 2 else "verify_dump")
    if mode in ("real-mlp", "all"):
        st_path = r"Model\model.safetensors-00001-of-00002.safetensors"
        d_dir = sys.argv[3] if len(sys.argv) > 3 else "real_mlp_dump"
        ok &= verify_real_mlp(st_path, d_dir)
    sys.exit(0 if ok else 1)
