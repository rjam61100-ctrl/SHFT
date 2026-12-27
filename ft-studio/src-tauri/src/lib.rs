use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, State};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

struct AppState {
    active_pid: Arc<Mutex<Option<u32>>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EnvInfo {
    pub repo_root: String,
    pub shft_bin: String,
    pub shft_found: bool,
    pub default_model_dir: String,
    pub default_data_dir: String,
    pub default_out_dir: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuInfo {
    pub gpu_name: String,
    pub api_version: String,
    pub is_uma: bool,
    pub vram_gib: f64,
    pub subgroup_size: String,
    pub coop_matrix: String,
    pub queues: String,
    pub raw_output: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrainConfig {
    pub shft_bin: String,
    pub model_dir: String,
    pub data_dir: String,
    pub out_dir: String,
    pub seq_len: u32,
    pub batch_size: u32,
    pub grad_accum: u32,
    pub epochs: u32,
    pub train_samples: u32,
    pub val_samples: u32,
    pub lr: f64,
    pub prefix_freeze: u32,
    pub topk_capacity: u32,
    pub use_fmr_2stage: bool,
    pub use_topk: bool,
    pub validate: bool,
}

#[derive(Debug, Clone, Serialize)]
struct LogEvent {
    level: String,
    text: String,
}

#[derive(Debug, Clone, Serialize)]
struct MetricEvent {
    epoch: u32,
    step: u32,
    total_steps: u32,
    stage: String,
    loss: f64,
    gnorm: f64,
    step_sec: f64,
    tok_per_sec: f64,
    vram_mib: f64,
    nan_skip: bool,
}

#[derive(Debug, Clone, Serialize)]
struct EpochSummaryEvent {
    epoch: u32,
    avg_train_loss: f64,
    val_loss: f64,
    val_ppl: f64,
    throughput: f64,
    total_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
struct EvalBeforeEvent {
    val_loss: f64,
    val_ppl: f64,
}

#[derive(Debug, Clone, Serialize)]
struct FmrLayerEvent {
    layer: u32,
    state: String,
    rank: u32,
}

#[derive(Debug, Clone, Serialize)]
struct StatusEvent {
    running: bool,
    mode: String,
    exit_code: Option<i32>,
    exported: bool,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ProfileMetrics {
    pub lin_fwd_ms: f64,
    pub lin_bwd_ms: f64,
    pub mlp_gemm_ms: f64,
    pub mlp_tflops: f64,
    pub delta_fwd_ms: f64,
    pub delta_bwd_ms: f64,
    pub lora_bwd_ms: f64,
    pub full_fwd_ms: f64,
    pub full_bwd_ms: f64,
    pub gqa_fwd_ms: f64,
    pub gqa_bwd_ms: f64,
    pub lm_head_ms: f64,
    pub est_s1_ms: f64,
    pub est_s1_tps: f64,
    pub est_s2_ms: f64,
    pub est_s2_tps: f64,
    pub vram_gib: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoraExportInfo {
    pub name: String,
    pub dir: String,
    pub has_log: bool,
    pub log_path: String,
    pub weights_mb: f64,
    pub active_layers: u32,
    pub frozen_layers: u32,
    pub lora_alpha: f64,
    pub lora_r_max: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct CsvMetricRow {
    pub epoch: u32,
    pub step: u32,
    pub loss: f64,
    pub grad_norm: f64,
    pub step_sec: f64,
    pub tok_per_sec: f64,
    pub vram_mib: f64,
    pub stage: String,
}

fn find_repo_root() -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.clone());
        if let Some(p) = cwd.parent() {
            candidates.push(p.to_path_buf());
            if let Some(gp) = p.parent() {
                candidates.push(gp.to_path_buf());
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..5 {
            if let Some(p) = cur {
                candidates.push(p.clone());
                cur = p.parent().map(|pp| pp.to_path_buf());
            }
        }
    }

    for c in &candidates {
        if c.join("CMakeLists.txt").exists() && c.join("shaders").exists() {
            return c.clone();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn find_exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()))
}

fn find_shft_binary(root: &Path) -> (String, bool) {
    let exe_name = if cfg!(windows) { "shft.exe" } else { "shft" };
    let mut candidates = Vec::new();
    if let Some(exe_dir) = find_exe_dir() {
        candidates.push(exe_dir.join("resources").join(exe_name));
        candidates.push(exe_dir.join(exe_name));
    }
    candidates.push(root.join("build").join(exe_name));
    candidates.push(root.join("build").join("Release").join(exe_name));
    candidates.push(root.join(exe_name));
    for c in candidates {
        if c.exists() {
            return (c.to_string_lossy().replace('\\', "/"), true);
        }
    }
    (root.join("build").join(exe_name).to_string_lossy().replace('\\', "/"), false)
}

fn find_script(name: &str, root: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(exe_dir) = find_exe_dir() {
        candidates.push(exe_dir.join("resources").join("scripts").join(name));
        candidates.push(exe_dir.join("scripts").join(name));
    }
    candidates.push(root.join("scripts").join(name));
    candidates.into_iter().find(|c| c.exists())
}

fn find_default_hf_model() -> String {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_default();
    if !home.is_empty() {
        let snap_root = PathBuf::from(&home)
            .join(".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots");
        if let Ok(entries) = fs::read_dir(&snap_root) {
            for e in entries.flatten() {
                if e.path().is_dir() {
                    return e.path().to_string_lossy().replace('\\', "/");
                }
            }
        }
    }
    String::new()
}

fn new_bg_command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

#[tauri::command]
fn detect_environment() -> EnvInfo {
    let root = find_repo_root();
    let (shft_bin, shft_found) = find_shft_binary(&root);
    let default_model_dir = find_default_hf_model();
    let default_data_dir = root.join("data_qwen35").to_string_lossy().replace('\\', "/");
    let default_out_dir = root.join("outputs_ft_studio").to_string_lossy().replace('\\', "/");
    EnvInfo {
        repo_root: root.to_string_lossy().replace('\\', "/"),
        shft_bin,
        shft_found,
        default_model_dir,
        default_data_dir,
        default_out_dir,
    }
}

#[tauri::command]
async fn probe_gpu(shft_bin: String) -> Result<GpuInfo, String> {
    tauri::async_runtime::spawn_blocking(move || probe_gpu_blocking(shft_bin))
        .await
        .map_err(|e| format!("probe task error: {}", e))?
}

fn probe_gpu_blocking(shft_bin: String) -> Result<GpuInfo, String> {
    let root = find_repo_root();
    let out = new_bg_command(&shft_bin)
        .arg("probe")
        .current_dir(&root)
        .output()
        .map_err(|e| format!("Failed to launch {}: {}", shft_bin, e))?;

    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let mut info = GpuInfo {
        gpu_name: "Unknown Vulkan GPU".into(),
        api_version: "1.3".into(),
        is_uma: false,
        vram_gib: 0.0,
        subgroup_size: "32".into(),
        coop_matrix: "Unknown".into(),
        queues: "Compute".into(),
        raw_output: text.clone(),
    };

    for line in text.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("GPU:") {
            info.gpu_name = v.trim().to_string();
        } else if let Some(v) = t.strip_prefix("API Version:") {
            info.api_version = v.trim().to_string();
        } else if let Some(v) = t.strip_prefix("Unified Memory (UMA):") {
            info.is_uma = v.trim().starts_with("YES");
        } else if let Some(v) = t.strip_prefix("DEVICE_LOCAL Heap:") {
            if let Some(num) = v.trim().split_whitespace().next() {
                if let Ok(g) = num.parse::<f64>() {
                    info.vram_gib = g;
                }
            }
        } else if let Some(v) = t.strip_prefix("Subgroup Size:") {
            info.subgroup_size = v.trim().to_string();
        } else if let Some(v) = t.strip_prefix("Cooperative Matrix (FP16->FP32 Acc):") {
            info.coop_matrix = v.trim().to_string();
        } else if let Some(v) = t.strip_prefix("Queues:") {
            info.queues = v.trim().to_string();
        }
    }

    Ok(info)
}

#[tauri::command]
fn stop_process(state: State<'_, AppState>, app: AppHandle) -> Result<(), String> {
    let pid_opt = {
        let mut guard = state.active_pid.lock().map_err(|_| "Lock poisoned")?;
        guard.take()
    };
    if let Some(pid) = pid_opt {
        #[cfg(windows)]
        {
            let _ = new_bg_command("taskkill")
                .args(["/F", "/T", "/PID", &pid.to_string()])
                .output();
        }
        #[cfg(not(windows))]
        {
            let _ = Command::new("kill")
                .args(["-9", &pid.to_string()])
                .output();
        }
        let _ = app.emit(
            "shft-log",
            LogEvent {
                level: "warn".into(),
                text: format!("[FT Studio] Process (PID {}) terminated by user.", pid),
            },
        );
        let _ = app.emit(
            "shft-status",
            StatusEvent {
                running: false,
                mode: "idle".into(),
                exit_code: Some(-1),
                exported: false,
            },
        );
    }
    Ok(())
}

fn spawn_streaming_process(
    app: AppHandle,
    active_pid: Arc<Mutex<Option<u32>>>,
    shft_bin: String,
    args: Vec<String>,
    mode: String,
) -> Result<(), String> {
    {
        let guard = active_pid.lock().map_err(|_| "Lock poisoned")?;
        if guard.is_some() {
            return Err("Another SHFT job is already running. Stop it first.".into());
        }
    }

    let root = find_repo_root();
    let mut cmd = new_bg_command(&shft_bin);
    cmd.args(&args)
        .current_dir(&root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn {}: {}", shft_bin, e))?;
    let pid = child.id();
    {
        let mut guard = active_pid.lock().map_err(|_| "Lock poisoned")?;
        *guard = Some(pid);
    }

    let _ = app.emit(
        "shft-status",
        StatusEvent {
            running: true,
            mode: mode.clone(),
            exit_code: None,
            exported: false,
        },
    );
    let _ = app.emit(
        "shft-log",
        LogEvent {
            level: "info".into(),
            text: format!("$ {} {}", shft_bin, args.join(" ")),
        },
    );

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let app_err = app.clone();
    if let Some(se) = stderr {
        std::thread::spawn(move || {
            let reader = BufReader::new(se);
            for line in reader.lines().map_while(Result::ok) {
                let _ = app_err.emit(
                    "shft-log",
                    LogEvent {
                        level: if line.contains("ERROR") || line.contains("FATAL") {
                            "err".into()
                        } else {
                            "warn".into()
                        },
                        text: line,
                    },
                );
            }
        });
    }

    std::thread::spawn(move || {
        let re_step = Regex::new(
            r"\[E(\d+)\s+Step\s+(\d+)/(\d+)\s+(\S+)\]\s+loss=([0-9.]+)\s+gnorm=([0-9.]+)(\s+\[NAN-SKIP\])?\s+time=([0-9.]+)s\s+\(([0-9.]+)\s+tok/s\)\s+VRAM=([0-9.]+)\s+MiB",
        )
        .unwrap();
        let re_epoch = Regex::new(
            r">>> Epoch (\d+) Summary: avg_train_loss=([0-9.]+) \| Val Loss=([0-9.]+) \| Val PPL=([0-9.]+) \| Throughput=([0-9.]+) tok/s \| Total=([0-9.]+) s",
        )
        .unwrap();
        let re_before =
            Regex::new(r"\[Eval BEFORE Fine-Tuning\] Val Loss = ([0-9.]+) \| Val PPL = ([0-9.]+)")
                .unwrap();
        let re_fmr = Regex::new(r"Layer (\d+): alpha=[0-9.]+ state=(\S+) rank=(\d+)").unwrap();

        let re_lin = Regex::new(r"LinearAttn Layer.*Fwd=([0-9.]+) ms, Bwd=([0-9.]+) ms").unwrap();
        let re_mlp =
            Regex::new(r"MLP 3x GEMM Fwd.*:\s*([0-9.]+) ms \(([0-9.]+) TFLOPS").unwrap();
        let re_dfwd = Regex::new(r"DeltaNet Recur Fwd:\s*([0-9.]+) ms").unwrap();
        let re_dbwd = Regex::new(r"DeltaNet Recur Bwd:\s*([0-9.]+) ms").unwrap();
        let re_lora = Regex::new(r"4x LoRA Bwd.*:\s*([0-9.]+) ms").unwrap();
        let re_full = Regex::new(r"FullAttn Layer.*Fwd=([0-9.]+) ms, Bwd=([0-9.]+) ms").unwrap();
        let re_gfwd = Regex::new(r"Zero-Spill GQA Fwd:\s*([0-9.]+) ms").unwrap();
        let re_gbwd = Regex::new(r"Zero-Spill GQA Bwd:\s*([0-9.]+) ms").unwrap();
        let re_lm = Regex::new(r"LM Head\+CE.*:\s*([0-9.]+) ms").unwrap();
        let re_s1 = Regex::new(r"ESTIMATED Stage 1.*:\s*([0-9.]+) ms \(([0-9.]+) tok/s").unwrap();
        let re_s2 = Regex::new(r"ESTIMATED Stage 2.*:\s*([0-9.]+) ms \(([0-9.]+) tok/s").unwrap();
        let re_vram = Regex::new(r"DeviceVRAM=([0-9.]+) GiB").unwrap();

        let mut prof = ProfileMetrics::default();
        let mut has_prof = false;
        let mut saw_export = false;
        let mut saw_steps = false;

        if let Some(so) = stdout {
            let reader = BufReader::new(so);
            for line in reader.lines().map_while(Result::ok) {
                let level = if line.contains("PASS") || line.contains("Exported") || line.contains(">>> Epoch") {
                    "success"
                } else if line.contains("FATAL") || line.contains("Failed") {
                    "err"
                } else {
                    "info"
                };
                let _ = app.emit(
                    "shft-log",
                    LogEvent {
                        level: level.into(),
                        text: line.clone(),
                    },
                );
                if line.contains("Exported trained LoRA adapters") {
                    saw_export = true;
                    let _ = app.emit("shft-exported", true);
                }

                if let Some(c) = re_step.captures(&line) {
                    saw_steps = true;
                    let _ = app.emit(
                        "shft-metric",
                        MetricEvent {
                            epoch: c[1].parse().unwrap_or(0),
                            step: c[2].parse().unwrap_or(0),
                            total_steps: c[3].parse().unwrap_or(1),
                            stage: c[4].to_string(),
                            loss: c[5].parse().unwrap_or(0.0),
                            gnorm: c[6].parse().unwrap_or(0.0),
                            nan_skip: c.get(7).is_some(),
                            step_sec: c[8].parse().unwrap_or(0.0),
                            tok_per_sec: c[9].parse().unwrap_or(0.0),
                            vram_mib: c[10].parse().unwrap_or(0.0),
                        },
                    );
                } else if let Some(c) = re_epoch.captures(&line) {
                    let _ = app.emit(
                        "shft-epoch",
                        EpochSummaryEvent {
                            epoch: c[1].parse().unwrap_or(0),
                            avg_train_loss: c[2].parse().unwrap_or(0.0),
                            val_loss: c[3].parse().unwrap_or(0.0),
                            val_ppl: c[4].parse().unwrap_or(0.0),
                            throughput: c[5].parse().unwrap_or(0.0),
                            total_sec: c[6].parse().unwrap_or(0.0),
                        },
                    );
                } else if let Some(c) = re_before.captures(&line) {
                    let _ = app.emit(
                        "shft-eval-before",
                        EvalBeforeEvent {
                            val_loss: c[1].parse().unwrap_or(0.0),
                            val_ppl: c[2].parse().unwrap_or(0.0),
                        },
                    );
                } else if let Some(c) = re_fmr.captures(&line) {
                    let _ = app.emit(
                        "shft-fmr-layer",
                        FmrLayerEvent {
                            layer: c[1].parse().unwrap_or(0),
                            state: c[2].to_string(),
                            rank: c[3].parse().unwrap_or(0),
                        },
                    );
                }

                // Profile metrics extraction
                if let Some(c) = re_vram.captures(&line) {
                    prof.vram_gib = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_lin.captures(&line) {
                    prof.lin_fwd_ms = c[1].parse().unwrap_or(0.0);
                    prof.lin_bwd_ms = c[2].parse().unwrap_or(0.0);
                    has_prof = true;
                }
                if let Some(c) = re_mlp.captures(&line) {
                    prof.mlp_gemm_ms = c[1].parse().unwrap_or(0.0);
                    prof.mlp_tflops = c[2].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_dfwd.captures(&line) {
                    prof.delta_fwd_ms = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_dbwd.captures(&line) {
                    prof.delta_bwd_ms = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_lora.captures(&line) {
                    prof.lora_bwd_ms = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_full.captures(&line) {
                    prof.full_fwd_ms = c[1].parse().unwrap_or(0.0);
                    prof.full_bwd_ms = c[2].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_gfwd.captures(&line) {
                    prof.gqa_fwd_ms = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_gbwd.captures(&line) {
                    prof.gqa_bwd_ms = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_lm.captures(&line) {
                    prof.lm_head_ms = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_s1.captures(&line) {
                    prof.est_s1_ms = c[1].parse().unwrap_or(0.0);
                    prof.est_s1_tps = c[2].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_s2.captures(&line) {
                    prof.est_s2_ms = c[1].parse().unwrap_or(0.0);
                    prof.est_s2_tps = c[2].parse().unwrap_or(0.0);
                    if has_prof {
                        let _ = app.emit("shft-profile", prof.clone());
                    }
                }
            }
        }

        let status = child.wait().ok();
        let code = status.and_then(|s| s.code());
        if let Ok(mut guard) = active_pid.lock() {
            if *guard == Some(pid) {
                *guard = None;
            }
        }
        // Fallback: verify exported manifest on disk if --out was passed
        if !saw_export && mode == "train" {
            if let Some(pos) = args.iter().position(|a| a == "--out") {
                if let Some(out_dir) = args.get(pos + 1) {
                    if PathBuf::from(out_dir).join("lora_manifest.json").exists() {
                        saw_export = true;
                    }
                }
            }
        }
        let _ = app.emit(
            "shft-status",
            StatusEvent {
                running: false,
                mode,
                exit_code: code,
                exported: saw_export || (saw_steps && code == Some(0)),
            },
        );
    });

    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalModelInfo {
    pub name: String,
    pub path: String,
    pub shards: u32,
    pub size_gb: f64,
    pub has_tokenizer: bool,
    pub complete: bool,
    pub missing_shards: Vec<String>,
}

fn inspect_safetensors_dir(dir: &Path, display_name: Option<String>) -> Option<LocalModelInfo> {
    if !dir.is_dir() {
        return None;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return None;
    };
    let re_shard = Regex::new(r"^(.*)-(\d{5})-of-(\d{5})\.safetensors$").ok()?;
    let mut total_bytes = 0u64;
    let mut st_count = 0u32;
    let mut shard_groups: std::collections::HashMap<(String, u32), std::collections::HashSet<u32>> =
        std::collections::HashMap::new();

    for e in entries.flatten() {
        let p = e.path();
        if !p.is_file() {
            continue;
        }
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname.ends_with(".safetensors") {
            st_count += 1;
            total_bytes += fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            if let Some(c) = re_shard.captures(fname) {
                let prefix = c[1].to_string();
                let idx: u32 = c[2].parse().unwrap_or(0);
                let tot: u32 = c[3].parse().unwrap_or(0);
                if tot > 0 && idx > 0 {
                    shard_groups.entry((prefix, tot)).or_default().insert(idx);
                }
            }
        }
    }
    if st_count == 0 {
        return None;
    }

    let mut missing = Vec::new();
    for ((prefix, tot), present) in &shard_groups {
        for i in 1..=*tot {
            if !present.contains(&i) {
                missing.push(format!("{}-{:05}-of-{:05}.safetensors", prefix, i, tot));
            }
        }
    }
    missing.sort();

    let has_tokenizer = dir.join("tokenizer.json").exists()
        || dir.join("tokenizer_config.json").exists()
        || dir.join("tokenizer.model").exists();
    let name = display_name.unwrap_or_else(|| {
        dir.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string()
    });

    Some(LocalModelInfo {
        name,
        path: dir.to_string_lossy().replace('\\', "/"),
        shards: st_count,
        size_gb: (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        has_tokenizer,
        complete: missing.is_empty(),
        missing_shards: missing,
    })
}

#[tauri::command]
async fn scan_local_models() -> Vec<LocalModelInfo> {
    tauri::async_runtime::spawn_blocking(|| {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut push_if_valid = |dir: &Path, label: Option<String>| {
            if let Some(info) = inspect_safetensors_dir(dir, label) {
                if info.complete && info.has_tokenizer {
                    let key = info.path.to_lowercase();
                    if seen.insert(key) {
                        out.push(info);
                    }
                }
            }
        };

        let home = std::env::var("USERPROFILE")
            .or_else(|_| std::env::var("HOME"))
            .unwrap_or_default();
        if !home.is_empty() {
            let home_path = PathBuf::from(&home);
            let hub = home_path.join(".cache/huggingface/hub");
            if let Ok(entries) = fs::read_dir(&hub) {
                for e in entries.flatten() {
                    let fname = e.file_name().to_string_lossy().to_string();
                    if !fname.starts_with("models--") {
                        continue;
                    }
                    let snaps = e.path().join("snapshots");
                    if let Ok(s_entries) = fs::read_dir(&snaps) {
                        for se in s_entries.flatten() {
                            push_if_valid(
                                &se.path(),
                                Some(fname.trim_start_matches("models--").replace("--", "/")),
                            );
                        }
                    }
                }
            }

            // Also scan common local folders (~/Downloads/* and ~/Models/*)
            for sub in ["Downloads", "Models"] {
                let base = home_path.join(sub);
                if base.is_dir() {
                    push_if_valid(&base, None);
                    if let Ok(entries) = fs::read_dir(&base) {
                        for e in entries.flatten() {
                            let p = e.path();
                            if p.is_dir() {
                                push_if_valid(&p, None);
                            }
                        }
                    }
                }
            }
        }

        // Scan ./Model and ../Model relative to cwd / executable
        if let Ok(cwd) = std::env::current_dir() {
            push_if_valid(&cwd.join("Model"), None);
            if let Some(parent) = cwd.parent() {
                push_if_valid(&parent.join("Model"), None);
            }
        }

        out.sort_by(|a, b| {
            let aq = a.name.to_lowercase().contains("qwen3.5-4b-base");
            let bq = b.name.to_lowercase().contains("qwen3.5-4b-base");
            bq.cmp(&aq).then_with(|| a.name.cmp(&b.name))
        });
        out
    })
    .await
    .unwrap_or_default()
}

#[tauri::command]
fn validate_model_path(path: String) -> Result<LocalModelInfo, String> {
    let raw = path.trim();
    if raw.is_empty() {
        return Err("モデルパスが未入力です。".into());
    }
    let p = PathBuf::from(raw);
    if !p.exists() {
        return Err(format!("指定されたパスが見つかりません: {}", raw));
    }
    if p.is_file() && raw.to_lowercase().ends_with(".gguf") {
        return Err("GGUF 単体ファイルには未対応です。Safetensors フォルダを指定してください。".into());
    }
    let dir = if p.is_file() {
        p.parent().map(|pp| pp.to_path_buf()).unwrap_or(p)
    } else {
        p
    };
    let info = inspect_safetensors_dir(&dir, None)
        .ok_or_else(|| format!("Safetensors ファイルが見つかりません: {}", dir.to_string_lossy()))?;
    if !info.complete {
        return Err(format!(
            "分割モデルが不完全です。不足ファイル: {}",
            info.missing_shards.join(", ")
        ));
    }
    if !info.has_tokenizer {
        return Err(format!(
            "トークナイザーファイルが不足しています（tokenizer.json / tokenizer_config.json を配置してください）: {}",
            dir.to_string_lossy()
        ));
    }
    Ok(info)
}

#[tauri::command]
async fn start_training(
    app: AppHandle,
    state: State<'_, AppState>,
    cfg: TrainConfig,
) -> Result<(), String> {
    // Unified Pre-Flight Validation (never spawn shft.exe with missing shards or invalid paths!)
    let validated = validate_model_path(cfg.model_dir.clone())?;
    let resolved_model_dir = validated.path.clone();
    let _ = app.emit(
        "shft-log",
        LogEvent {
            level: "success".into(),
            text: format!(
                "プリフライト検証 OK: {} ({} シャード / {:.2} GiB)",
                validated.path, validated.shards, validated.size_gb
            ),
        },
    );

    let data_path = PathBuf::from(cfg.data_dir.trim());
    if !data_path.exists() {
        return Err(format!("データセットが見つかりません: {}", cfg.data_dir));
    }
    let mut resolved_data_dir = cfg.data_dir.clone();

    // If user selected a .json / .jsonl file, auto-tokenize into <out_dir>/prepared_data first!
    if data_path.is_file() {
        let root = find_repo_root();
        let script = find_script("prepare_dataset_any.py", &root)
            .ok_or_else(|| "scripts/prepare_dataset_any.py が見つかりません".to_string())?;
        let prep_dir = PathBuf::from(cfg.out_dir.trim()).join("prepared_data");
        let work_dir = PathBuf::from(cfg.out_dir.trim());
        let _ = fs::create_dir_all(&work_dir);
        let prep_dir_str = prep_dir.to_string_lossy().replace('\\', "/");
        let _ = app.emit(
            "shft-log",
            LogEvent {
                level: "info".into(),
                text: format!(
                    "データセットを自動トークナイズ中: {} (seq={})",
                    cfg.data_dir, cfg.seq_len
                ),
            },
        );
        let src_data = cfg.data_dir.clone();
        let model_dir_c = resolved_model_dir.clone();
        let seq_s = cfg.seq_len.to_string();
        let tr_s = cfg.train_samples.to_string();
        let va_s = cfg.val_samples.to_string();
        let prep_out = tauri::async_runtime::spawn_blocking(move || {
            new_bg_command("python")
                .arg(script)
                .arg(&src_data)
                .arg(&model_dir_c)
                .arg(&prep_dir_str)
                .arg(&seq_s)
                .arg(&tr_s)
                .arg(&va_s)
                .current_dir(&work_dir)
                .output()
                .map_err(|e| format!("トークナイザー起動失敗: {}", e))
                .and_then(|out| {
                    if !out.status.success() {
                        Err(format!(
                            "データセット変換失敗: {}{}",
                            String::from_utf8_lossy(&out.stdout),
                            String::from_utf8_lossy(&out.stderr)
                        ))
                    } else {
                        Ok((prep_dir_str, String::from_utf8_lossy(&out.stdout).trim().to_string()))
                    }
                })
        })
        .await
        .map_err(|e| format!("変換タスクエラー: {}", e))??;

        let _ = app.emit(
            "shft-log",
            LogEvent {
                level: "success".into(),
                text: prep_out.1,
            },
        );
        resolved_data_dir = prep_out.0;
    }

    // Read dataset_meta.json if present to prevent 0-step silent exits when samples < batch * accum
    let mut eff_accum = cfg.grad_accum.max(1);
    let mut eff_train_samples = cfg.train_samples;
    let meta_path = PathBuf::from(&resolved_data_dir).join("dataset_meta.json");
    if let Ok(raw) = fs::read_to_string(&meta_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(nt) = v.get("num_train").and_then(|x| x.as_u64()) {
                let avail = nt as u32;
                if avail > 0 && eff_train_samples > avail {
                    eff_train_samples = avail;
                }
                let max_accum = (eff_train_samples / cfg.batch_size.max(1)).max(1);
                if eff_accum > max_accum {
                    let _ = app.emit(
                        "shft-log",
                        LogEvent {
                            level: "warn".into(),
                            text: format!(
                                "学習件数 ({}) に合わせて勾配累積を {} → {} に自動調整しました",
                                eff_train_samples, eff_accum, max_accum
                            ),
                        },
                    );
                    eff_accum = max_accum;
                }
            }
        }
    }

    let mut args = vec![
        "qwen35-train".to_string(),
        "--seq".into(),
        cfg.seq_len.to_string(),
        "--batch".into(),
        cfg.batch_size.to_string(),
        "--accum".into(),
        eff_accum.to_string(),
        "--epochs".into(),
        cfg.epochs.to_string(),
        "--train-samples".into(),
        eff_train_samples.to_string(),
        "--val-samples".into(),
        cfg.val_samples.to_string(),
        "--lr".into(),
        format!("{:.2e}", cfg.lr),
        "--prefix-freeze".into(),
        cfg.prefix_freeze.to_string(),
        "--topk".into(),
        cfg.topk_capacity.to_string(),
        "--data".into(),
        resolved_data_dir,
        "--out".into(),
        cfg.out_dir,
    ];
    if !resolved_model_dir.trim().is_empty() {
        args.push("--model".into());
        args.push(resolved_model_dir);
    }
    if !cfg.use_fmr_2stage {
        args.push("--no-freeze".into());
    }
    if !cfg.use_topk {
        args.push("--no-topk".into());
    }
    if cfg.validate {
        args.push("--validate".into());
    }

    spawn_streaming_process(
        app,
        state.active_pid.clone(),
        cfg.shft_bin,
        args,
        "train".into(),
    )
}

#[tauri::command]
fn run_profile(
    app: AppHandle,
    state: State<'_, AppState>,
    shft_bin: String,
    model_dir: String,
    seq_len: u32,
    batch_size: u32,
) -> Result<(), String> {
    let mut args = vec![
        "qwen35-profile".to_string(),
        "--seq".into(),
        seq_len.to_string(),
        "--batch".into(),
        batch_size.to_string(),
    ];
    if !model_dir.trim().is_empty() {
        args.push("--model".into());
        args.push(model_dir);
    }
    spawn_streaming_process(app, state.active_pid.clone(), shft_bin, args, "profile".into())
}

#[tauri::command]
fn run_verify(
    app: AppHandle,
    state: State<'_, AppState>,
    shft_bin: String,
    validate: bool,
) -> Result<(), String> {
    let mut args = vec!["verify".to_string()];
    if validate {
        args.push("--validate".into());
    }
    spawn_streaming_process(app, state.active_pid.clone(), shft_bin, args, "verify".into())
}

#[tauri::command]
fn list_lora_exports() -> Vec<LoraExportInfo> {
    let root = find_repo_root();
    let mut res = Vec::new();
    let Ok(entries) = fs::read_dir(&root) else {
        return res;
    };
    for e in entries.flatten() {
        let p = e.path();
        if !p.is_dir() {
            continue;
        }
        let manifest_path = p.join("lora_manifest.json");
        if !manifest_path.exists() {
            continue;
        }
        let weights_path = p.join("lora_weights.bin");
        let log_path = p.join("train_log.csv");
        let weights_mb = fs::metadata(&weights_path)
            .map(|m| m.len() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);

        let mut active_layers = 0u32;
        let mut frozen_layers = 0u32;
        let mut lora_alpha = 32.0;
        let mut lora_r_max = 16u32;

        if let Ok(raw) = fs::read_to_string(&manifest_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                lora_alpha = v.get("lora_alpha").and_then(|x| x.as_f64()).unwrap_or(32.0);
                lora_r_max = v.get("lora_r_max").and_then(|x| x.as_u64()).unwrap_or(16) as u32;
                if let Some(arr) = v.get("layers").and_then(|x| x.as_array()) {
                    for ly in arr {
                        let r = ly.get("final_rank").and_then(|x| x.as_u64()).unwrap_or(0);
                        if r > 0 {
                            active_layers += 1;
                        } else {
                            frozen_layers += 1;
                        }
                    }
                }
            }
        }

        res.push(LoraExportInfo {
            name: e.file_name().to_string_lossy().to_string(),
            dir: p.to_string_lossy().replace('\\', "/"),
            has_log: log_path.exists(),
            log_path: log_path.to_string_lossy().replace('\\', "/"),
            weights_mb,
            active_layers,
            frozen_layers,
            lora_alpha,
            lora_r_max,
        });
    }
    res.sort_by(|a, b| a.name.cmp(&b.name));
    res
}

#[tauri::command]
fn read_train_log(csv_path: String) -> Result<Vec<CsvMetricRow>, String> {
    let raw = fs::read_to_string(&csv_path)
        .map_err(|e| format!("Failed to read {}: {}", csv_path, e))?;
    let mut rows = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 8 {
            rows.push(CsvMetricRow {
                epoch: parts[0].parse().unwrap_or(0),
                step: parts[1].parse().unwrap_or(0),
                loss: parts[2].parse().unwrap_or(0.0),
                grad_norm: parts[3].parse().unwrap_or(0.0),
                step_sec: parts[4].parse().unwrap_or(0.0),
                tok_per_sec: parts[5].parse().unwrap_or(0.0),
                vram_mib: parts[6].parse().unwrap_or(0.0),
                stage: parts[7].to_string(),
            });
        }
    }
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct SystemTelemetry {
    pub gpu_load_pct: f64,
    pub cpu_load_pct: f64,
    pub gpu_temp_c: Option<f64>,
    pub vram_used_gib: f64,
    pub vram_shared_gib: f64,
    pub ram_used_gib: f64,
    pub ram_total_gib: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportResult {
    pub ok: bool,
    pub format: String,
    pub output_path: String,
    pub message: String,
}

#[tauri::command]
async fn get_system_telemetry() -> SystemTelemetry {
    tauri::async_runtime::spawn_blocking(get_system_telemetry_blocking)
        .await
        .unwrap_or_default()
}

fn get_system_telemetry_blocking() -> SystemTelemetry {
    let mut t = SystemTelemetry::default();
    #[cfg(windows)]
    {
        // Fast single PowerShell call on a background blocking thread (never blocks UI!).
        let script = r#"
$ErrorActionPreference = 'SilentlyContinue'
$cpu = 0.0
$c1 = Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average
if ($c1) { $cpu = [double]$c1.Average }
$os = Get-CimInstance Win32_OperatingSystem
$ramTot = if ($os) { [double]$os.TotalVisibleMemorySize / 1048576.0 } else { 0.0 }
$ramFree = if ($os) { [double]$os.FreePhysicalMemory / 1048576.0 } else { 0.0 }
$ramUsed = [math]::Max(0.0, $ramTot - $ramFree)
$gpu = 0.0; $ded = 0.0; $shd = 0.0
$gOut = Get-Counter '\GPU Engine(*engtype_Compute*)\Utilization Percentage' -MaxSamples 1
if ($gOut) {
  $gpu = ($gOut.CounterSamples | Measure-Object -Property CookedValue -Sum).Sum
}
$mOut = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage' -MaxSamples 1
if ($mOut) {
  $dMax = ($mOut.CounterSamples | Where-Object { $_.Path -like '*Dedicated Usage*' } | Measure-Object -Property CookedValue -Max).Maximum
  $sMax = ($mOut.CounterSamples | Where-Object { $_.Path -like '*Shared Usage*' } | Measure-Object -Property CookedValue -Max).Maximum
  if ($dMax) { $ded = [double]$dMax / 1073741824.0 }
  if ($sMax) { $shd = [double]$sMax / 1073741824.0 }
}
$temp = $null
$tz = Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature | Select-Object -First 1
if ($tz -and $tz.CurrentTemperature -gt 2732) { $temp = [math]::Round(($tz.CurrentTemperature / 10.0) - 273.15, 1) }
@{
  cpu = [math]::Round($cpu, 1)
  gpu = [math]::Round([math]::Min(100.0, [double]$gpu), 1)
  ded = [math]::Round($ded, 2)
  shd = [math]::Round($shd, 2)
  ramUsed = [math]::Round($ramUsed, 2)
  ramTot = [math]::Round($ramTot, 2)
  temp = $temp
} | ConvertTo-Json -Compress
"#;
        if let Ok(out) = new_bg_command("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .output()
        {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                t.cpu_load_pct = v.get("cpu").and_then(|x| x.as_f64()).unwrap_or(0.0);
                t.gpu_load_pct = v.get("gpu").and_then(|x| x.as_f64()).unwrap_or(0.0);
                t.vram_used_gib = v.get("ded").and_then(|x| x.as_f64()).unwrap_or(0.0);
                t.vram_shared_gib = v.get("shd").and_then(|x| x.as_f64()).unwrap_or(0.0);
                t.ram_used_gib = v.get("ramUsed").and_then(|x| x.as_f64()).unwrap_or(0.0);
                t.ram_total_gib = v.get("ramTot").and_then(|x| x.as_f64()).unwrap_or(0.0);
                t.gpu_temp_c = v.get("temp").and_then(|x| x.as_f64());
            }
        }
    }
    t
}

#[tauri::command]
fn prepare_project_dir(project_dir: String, project_name: String) -> Result<String, String> {
    let base = PathBuf::from(project_dir.trim());
    let name = if project_name.trim().is_empty() {
        "shft-project".to_string()
    } else {
        project_name.trim().to_string()
    };
    let full = base.join(name);
    fs::create_dir_all(&full).map_err(|e| format!("フォルダ作成に失敗: {}", e))?;
    Ok(full.to_string_lossy().replace('\\', "/"))
}

#[tauri::command]
async fn run_benchmark_script(out_dir: String, data_dir: String) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || run_benchmark_script_blocking(out_dir, data_dir))
        .await
        .map_err(|e| format!("benchmark task error: {}", e))?
}

fn run_benchmark_script_blocking(out_dir: String, data_dir: String) -> Result<serde_json::Value, String> {
    let root = find_repo_root();
    let script = find_script("bench_compare.py", &root)
        .ok_or_else(|| "scripts/bench_compare.py が見つかりません".to_string())?;
    // Prefer <out_dir>/prepared_data if it exists (created when user picked a .json/.jsonl dataset)
    let prep_dir = PathBuf::from(out_dir.trim()).join("prepared_data");
    let resolved_data = if prep_dir.join("dataset_meta.json").exists() {
        prep_dir.to_string_lossy().replace('\\', "/")
    } else {
        let dp = PathBuf::from(data_dir.trim());
        if dp.is_file() {
            dp.parent()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or(data_dir)
        } else {
            data_dir
        }
    };
    let work_dir = PathBuf::from(out_dir.trim());
    let _ = fs::create_dir_all(&work_dir);
    let out = new_bg_command("python")
        .arg(script)
        .arg(&out_dir)
        .arg(&out_dir)
        .arg(&resolved_data)
        .current_dir(&work_dir)
        .output()
        .map_err(|e| format!("ベンチマーク実行に失敗: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "ベンチマークエラー: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let json_path = if work_dir.join("exp_capability_benchmark.json").exists() {
        work_dir.join("exp_capability_benchmark.json")
    } else {
        root.join("exp_capability_benchmark.json")
    };
    let raw = fs::read_to_string(&json_path)
        .map_err(|e| format!("ベンチマーク結果の読み込みに失敗: {}", e))?;
    serde_json::from_str(&raw).map_err(|e| format!("JSON解析エラー: {}", e))
}

#[tauri::command]
async fn export_adapter_package(
    project_dir: String,
    format: String,
    quant: String,
) -> Result<ExportResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let dir = PathBuf::from(project_dir.trim());
        if !dir.exists() {
            return Err(format!("出力先フォルダが存在しません: {}", project_dir));
        }
        let root = find_repo_root();
        let script = find_script("export_model.py", &root)
            .ok_or_else(|| "scripts/export_model.py が見つかりません".to_string())?;
        let out = new_bg_command("python")
            .arg(script)
            .arg("--source")
            .arg(&project_dir)
            .arg("--format")
            .arg(&format)
            .arg("--quant")
            .arg(&quant)
            .current_dir(&dir)
            .output()
            .map_err(|e| format!("エクスポート起動失敗: {}", e))?;

        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if !out.status.success() {
            return Err(format!("エクスポート失敗:\n{}{}", stderr, stdout));
        }

        let mut output_path = dir.join("export").to_string_lossy().replace('\\', "/");
        let mut size_str = String::new();
        for line in stdout.lines() {
            if let Some(rest) = line.strip_prefix("EXPORT_OK ") {
                if let Some(pi) = rest.find("path=") {
                    let after = &rest[pi + 5..];
                    let path_part = after.split(" size_mb=").next().unwrap_or(after);
                    let path_part = path_part.split(" merged=").next().unwrap_or(path_part);
                    output_path = path_part.trim().replace('\\', "/");
                }
                if let Some(si) = rest.find("size_mb=") {
                    size_str = format!(" ({} MiB)", rest[si + 8..].trim());
                }
            }
        }

        Ok(ExportResult {
            ok: true,
            format: format.clone(),
            output_path,
            message: format!("{} 形式で実モデルファイルを書き出しました{}", quant, size_str),
        })
    })
    .await
    .map_err(|e| format!("export task error: {}", e))?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(AppState {
            active_pid: Arc::new(Mutex::new(None)),
        })
        .invoke_handler(tauri::generate_handler![
            detect_environment,
            probe_gpu,
            start_training,
            stop_process,
            run_profile,
            run_verify,
            list_lora_exports,
            read_train_log,
            get_system_telemetry,
            prepare_project_dir,
            run_benchmark_script,
            export_adapter_package,
            scan_local_models,
            validate_model_path,
        ])
        .run(tauri::generate_context!())
        .expect("error while running FT Studio");
}
