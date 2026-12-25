import csv
import json
import os
import re
import sys
import numpy as np


def load_train_log(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "epoch": int(r["epoch"]),
                "step": int(r["step"]),
                "loss": float(r["loss"]),
                "grad_norm": float(r["grad_norm"]),
                "step_sec": float(r["step_sec"]),
                "tok_per_sec": float(r["tok_per_sec"]),
                "vram_mib": float(r["vram_mib"]),
                "stage": r["stage"],
            })
    return rows


def load_telemetry(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({
                    "gpu_compute_pct": float(r["gpu_compute_pct"]),
                    "gpu_3d_pct": float(r["gpu_3d_pct"]),
                    "ded_vram_mib": float(r["ded_vram_mib"]),
                    "shared_vram_mib": float(r["shared_vram_mib"]),
                })
            except Exception:
                continue
    return rows


def parse_run_log(path):
    res = {"val_before": None, "epochs": [], "nan_skips": 0, "fmr_skipped": None, "irm_cache_s": None}
    if not os.path.exists(path):
        return res
    with open(path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    m = re.search(r"Eval BEFORE Fine-Tuning\] Val Loss = ([\d.]+) \| Val PPL = ([\d.]+)", txt)
    if m:
        res["val_before"] = {"loss": float(m.group(1)), "ppl": float(m.group(2))}
    for em in re.finditer(
        r"Epoch (\d+) Summary: avg_train_loss=([\d.]+) \| Val Loss=([\d.]+) \| Val PPL=([\d.]+) \| Throughput=([\d.]+) tok/s \| Total=([\d.]+) s",
        txt,
    ):
        res["epochs"].append({
            "epoch": int(em.group(1)),
            "avg_train_loss": float(em.group(2)),
            "val_loss": float(em.group(3)),
            "val_ppl": float(em.group(4)),
            "throughput": float(em.group(5)),
            "total_s": float(em.group(6)),
        })
    res["nan_skips"] = txt.count("[NAN-SKIP]")
    fm = re.search(r"skipped layers: (\d+)/(\d+)", txt)
    if fm:
        res["fmr_skipped"] = f"{fm.group(1)}/{fm.group(2)}"
    im = re.search(r"Cached quantized .* in ([\d.]+) s", txt)
    if im:
        res["irm_cache_s"] = float(im.group(1))
    return res


def summarize_dir(name, d):
    log_p = os.path.join(d, "train_log.csv")
    tel_p = os.path.join(d, "gpu_telemetry.csv")
    run_p = os.path.join(d, "run.log")
    if not os.path.exists(log_p):
        print(f"[{name}] train_log.csv not found in {d}")
        return None
    rows = load_train_log(log_p)
    tel = load_telemetry(tel_p)
    info = parse_run_log(run_p)

    e1 = [r for r in rows if r["epoch"] == 1]
    e2 = [r for r in rows if r["epoch"] == 2]
    all_tps = [r["tok_per_sec"] for r in rows]
    e1_tps = [r["tok_per_sec"] for r in e1]
    e2_tps = [r["tok_per_sec"] for r in e2]
    vrams = [r["vram_mib"] for r in rows]

    out = {
        "name": name,
        "dir": d,
        "steps": len(rows),
        "val_before": info["val_before"],
        "epochs": info["epochs"],
        "nan_skips": info["nan_skips"],
        "fmr_skipped": info["fmr_skipped"],
        "irm_cache_s": info["irm_cache_s"],
        "avg_tps_all": float(np.mean(all_tps)) if all_tps else 0.0,
        "avg_tps_e1": float(np.mean(e1_tps)) if e1_tps else 0.0,
        "avg_tps_e2": float(np.mean(e2_tps)) if e2_tps else 0.0,
        "peak_tps": float(np.max(all_tps)) if all_tps else 0.0,
        "total_step_s": float(np.sum([r["step_sec"] for r in rows])),
        "vram_engine_avg_mib": float(np.mean(vrams)) if vrams else 0.0,
        "vram_engine_max_mib": float(np.max(vrams)) if vrams else 0.0,
        "first_loss": rows[0]["loss"] if rows else 0.0,
        "last_loss": rows[-1]["loss"] if rows else 0.0,
        "grad_norm_mean": float(np.mean([r["grad_norm"] for r in rows])) if rows else 0.0,
        "grad_norm_max": float(np.max([r["grad_norm"] for r in rows])) if rows else 0.0,
    }
    if tel:
        gc = [t["gpu_compute_pct"] for t in tel if t["gpu_compute_pct"] > 0]
        dv = [t["ded_vram_mib"] for t in tel]
        sv = [t["shared_vram_mib"] for t in tel]
        out["telemetry_samples"] = len(tel)
        out["gpu_compute_avg_pct"] = float(np.mean(gc)) if gc else 0.0
        out["gpu_compute_p95_pct"] = float(np.percentile(gc, 95)) if gc else 0.0
        out["gpu_compute_max_pct"] = float(np.max(gc)) if gc else 0.0
        out["ded_vram_avg_mib"] = float(np.mean(dv)) if dv else 0.0
        out["ded_vram_max_mib"] = float(np.max(dv)) if dv else 0.0
        out["shared_vram_max_mib"] = float(np.max(sv)) if sv else 0.0
    return out


def main():
    lora_dir = sys.argv[1] if len(sys.argv) > 1 else "exp_lora_2048"
    shft_dir = sys.argv[2] if len(sys.argv) > 2 else "exp_shft_2048"

    s_lora = summarize_dir("Dense LoRA (32L)", lora_dir)
    s_shft = summarize_dir("SHFT (Dynamic FMR+IRM+Top-k)", shft_dir)

    print("=== LoRA vs SHFT Training & System Telemetry Analysis ===")
    for s in [s_lora, s_shft]:
        if not s:
            continue
        print(f"\n[{s['name']}] ({s['dir']})")
        print(f"  Steps: {s['steps']} | Total Train Time: {s['total_step_s']:.1f} s ({s['total_step_s']/60:.1f} min) | IRM Cache: {s['irm_cache_s']} s")
        print(f"  Throughput: E1={s['avg_tps_e1']:.1f} tok/s | E2={s['avg_tps_e2']:.1f} tok/s | Peak={s['peak_tps']:.1f} tok/s")
        print(f"  Train Loss: {s['first_loss']:.4f} -> {s['last_loss']:.4f} | GradNorm mean={s['grad_norm_mean']:.3f} max={s['grad_norm_max']:.3f} | NaN skips={s['nan_skips']}")
        if s["val_before"]:
            print(f"  Val BEFORE: loss={s['val_before']['loss']:.4f}, PPL={s['val_before']['ppl']:.2f}")
        for ep in s["epochs"]:
            print(f"  Val E{ep['epoch']}:     loss={ep['val_loss']:.4f}, PPL={ep['val_ppl']:.2f} (avg_train={ep['avg_train_loss']:.4f}, {ep['throughput']:.1f} tok/s, {ep['total_s']:.1f}s)")
        print(f"  FMR Skipped: {s['fmr_skipped']}")
        print(f"  Engine VRAM: avg={s['vram_engine_avg_mib']:.1f} MiB | max={s['vram_engine_max_mib']:.1f} MiB")
        if s.get("telemetry_samples"):
            print(f"  Windows GPU Compute: avg={s['gpu_compute_avg_pct']:.1f}% | p95={s['gpu_compute_p95_pct']:.1f}% | max={s['gpu_compute_max_pct']:.1f}% ({s['telemetry_samples']} samples)")
            print(f"  Windows Adapter VRAM: Ded avg={s['ded_vram_avg_mib']:.1f} / max={s['ded_vram_max_mib']:.1f} MiB | Shared max={s['shared_vram_max_mib']:.1f} MiB")

    with open("exp_training_analysis.json", "w", encoding="utf-8") as f:
        json.dump({"lora": s_lora, "shft": s_shft}, f, ensure_ascii=False, indent=2)
    print("\nSaved exp_training_analysis.json")


if __name__ == "__main__":
    main()
