import React, { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  CheckCircle2,
  Cpu,
  FolderOpen,
  Gauge,
  History,
  Layers,
  Play,
  RefreshCw,
  ShieldCheck,
  Sliders,
  Square,
  Terminal,
  Trash2,
  Zap,
} from "lucide-react";
import {
  CsvMetricRow,
  EnvInfo,
  EpochSummary,
  FmrLayerState,
  GpuInfo,
  LogEntry,
  LoraExportInfo,
  MetricPoint,
  ProfileMetrics,
  TrainConfig,
} from "./types";
import { LayerHeatmap, MetricChart } from "./components/Charts";

type TabId = "tune" | "profiler" | "history" | "verify";

const BASELINE_TPS = 69.1;

interface Preset {
  id: string;
  name: string;
  badge: string;
  sub: string;
  patch: Partial<TrainConfig>;
}

const PRESETS: Preset[] = [
  {
    id: "balanced",
    name: "Balanced 50%",
    badge: "15.5×",
    sub: "16/32 freeze · ~1,074 tok/s",
    patch: {
      batch_size: 2,
      grad_accum: 2,
      prefix_freeze: 16,
      topk_capacity: 384,
      use_fmr_2stage: true,
      use_topk: true,
    },
  },
  {
    id: "turbo20",
    name: "Turbo 20x",
    badge: "20.0×",
    sub: "20/32 freeze · ~1,377 tok/s",
    patch: {
      batch_size: 2,
      grad_accum: 2,
      prefix_freeze: 20,
      topk_capacity: 384,
      use_fmr_2stage: true,
      use_topk: true,
    },
  },
  {
    id: "ultra27",
    name: "Ultra 27x",
    badge: "27.6×",
    sub: "24/32 freeze · ~1,905 tok/s",
    patch: {
      batch_size: 2,
      grad_accum: 2,
      prefix_freeze: 24,
      topk_capacity: 384,
      use_fmr_2stage: true,
      use_topk: true,
    },
  },
  {
    id: "dense",
    name: "Full 32L Dense",
    badge: "8.1×",
    sub: "0% freeze · ~558 tok/s",
    patch: {
      batch_size: 2,
      grad_accum: 2,
      prefix_freeze: 0,
      use_fmr_2stage: false,
      use_topk: false,
    },
  },
];

export default function App() {
  const [tab, setTab] = useState<TabId>("tune");
  const [env, setEnv] = useState<EnvInfo | null>(null);
  const [gpu, setGpu] = useState<GpuInfo | null>(null);
  const [gpuError, setGpuError] = useState<string>("");

  const [activePreset, setActivePreset] = useState<string>("turbo20");
  const [cfg, setCfg] = useState<TrainConfig>({
    shft_bin: "build/shft.exe",
    model_dir: "",
    data_dir: "data_qwen35",
    out_dir: "outputs_ft_studio",
    seq_len: 512,
    batch_size: 2,
    grad_accum: 2,
    epochs: 2,
    train_samples: 128,
    val_samples: 32,
    lr: 1.5e-4,
    prefix_freeze: 20,
    topk_capacity: 384,
    use_fmr_2stage: true,
    use_topk: true,
    validate: false,
  });

  const [running, setRunning] = useState(false);
  const [runMode, setRunMode] = useState("idle");
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [metrics, setMetrics] = useState<MetricPoint[]>([]);
  const [epochs, setEpochs] = useState<EpochSummary[]>([]);
  const [evalBefore, setEvalBefore] = useState<{ val_loss: number; val_ppl: number } | null>(null);
  const [fmrLayers, setFmrLayers] = useState<FmrLayerState[]>([]);
  const [profile, setProfile] = useState<ProfileMetrics | null>(null);
  const [profSeq, setProfSeq] = useState(512);
  const [profBatch, setProfBatch] = useState(2);

  const [exportsList, setExportsList] = useState<LoraExportInfo[]>([]);
  const [selectedExport, setSelectedExport] = useState<LoraExportInfo | null>(null);
  const [historyMetrics, setHistoryMetrics] = useState<MetricPoint[]>([]);
  const [verifyValidate, setVerifyValidate] = useState(true);

  const logIdRef = useRef(1);
  const consoleEndRef = useRef<HTMLDivElement | null>(null);

  const pushLog = (level: LogEntry["level"], text: string) => {
    const id = logIdRef.current++;
    setLogs((prev) => {
      const next = [...prev, { id, level, text }];
      return next.length > 600 ? next.slice(next.length - 600) : next;
    });
  };

  const refreshExports = async () => {
    try {
      const list = await invoke<LoraExportInfo[]>("list_lora_exports");
      setExportsList(list);
    } catch {
      // ignore
    }
  };

  const refreshGpu = async (binPath: string) => {
    setGpuError("");
    try {
      const info = await invoke<GpuInfo>("probe_gpu", { shftBin: binPath });
      setGpu(info);
    } catch (e) {
      setGpuError(String(e));
    }
  };

  useEffect(() => {
    (async () => {
      try {
        const e = await invoke<EnvInfo>("detect_environment");
        setEnv(e);
        setCfg((prev) => ({
          ...prev,
          shft_bin: e.shft_bin,
          model_dir: e.default_model_dir || prev.model_dir,
          data_dir: e.default_data_dir || prev.data_dir,
          out_dir: e.default_out_dir || prev.out_dir,
        }));
        if (e.shft_found) {
          refreshGpu(e.shft_bin);
        }
        refreshExports();
      } catch (err) {
        pushLog("err", `[FT Studio] Environment probe error: ${err}`);
      }
    })();

    const unsubs: Array<Promise<() => void>> = [];

    unsubs.push(
      listen<{ level: LogEntry["level"]; text: string }>("shft-log", (ev) => {
        pushLog(ev.payload.level, ev.payload.text);
      })
    );
    unsubs.push(
      listen<{ running: boolean; mode: string; exit_code: number | null }>("shft-status", (ev) => {
        setRunning(ev.payload.running);
        setRunMode(ev.payload.running ? ev.payload.mode : "idle");
        if (!ev.payload.running) {
          refreshExports();
          if (ev.payload.exit_code === 0) {
            pushLog("success", `[FT Studio] Job (${ev.payload.mode}) completed successfully.`);
          } else if (ev.payload.exit_code !== null && ev.payload.exit_code !== -1) {
            pushLog("err", `[FT Studio] Job exited with code ${ev.payload.exit_code}.`);
          }
        }
      })
    );
    unsubs.push(
      listen<Omit<MetricPoint, "globalStep">>("shft-metric", (ev) => {
        setMetrics((prev) => [...prev, { ...ev.payload, globalStep: prev.length + 1 }]);
      })
    );
    unsubs.push(
      listen<EpochSummary>("shft-epoch", (ev) => {
        setEpochs((prev) => [...prev, ev.payload]);
      })
    );
    unsubs.push(
      listen<{ val_loss: number; val_ppl: number }>("shft-eval-before", (ev) => {
        setEvalBefore(ev.payload);
      })
    );
    unsubs.push(
      listen<FmrLayerState>("shft-fmr-layer", (ev) => {
        setFmrLayers((prev) => {
          const idx = prev.findIndex((x) => x.layer === ev.payload.layer);
          if (idx >= 0) {
            const copy = [...prev];
            copy[idx] = ev.payload;
            return copy;
          }
          return [...prev, ev.payload];
        });
      })
    );
    unsubs.push(
      listen<ProfileMetrics>("shft-profile", (ev) => {
        setProfile(ev.payload);
      })
    );

    return () => {
      unsubs.forEach((p) => p.then((fn) => fn()));
    };
  }, []);

  useEffect(() => {
    consoleEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  const applyPreset = (p: Preset) => {
    setActivePreset(p.id);
    setCfg((prev) => ({ ...prev, ...p.patch }));
  };

  const pickDirectory = async (field: "model_dir" | "data_dir" | "out_dir") => {
    const selected = await open({ directory: true, multiple: false });
    if (typeof selected === "string" && selected.length > 0) {
      setCfg((prev) => ({ ...prev, [field]: selected.replace(/\\/g, "/") }));
    }
  };

  const pickBinary = async () => {
    const selected = await open({ directory: false, multiple: false });
    if (typeof selected === "string" && selected.length > 0) {
      const normalized = selected.replace(/\\/g, "/");
      setCfg((prev) => ({ ...prev, shft_bin: normalized }));
      refreshGpu(normalized);
    }
  };

  const handleStartTraining = async () => {
    setMetrics([]);
    setEpochs([]);
    setEvalBefore(null);
    setFmrLayers([]);
    setLogs([]);
    try {
      await invoke("start_training", { cfg });
    } catch (e) {
      pushLog("err", String(e));
    }
  };

  const handleStop = async () => {
    try {
      await invoke("stop_process");
    } catch (e) {
      pushLog("err", String(e));
    }
  };

  const handleRunProfile = async () => {
    setProfile(null);
    setLogs([]);
    try {
      await invoke("run_profile", {
        shftBin: cfg.shft_bin,
        modelDir: cfg.model_dir,
        seqLen: profSeq,
        batchSize: profBatch,
      });
    } catch (e) {
      pushLog("err", String(e));
    }
  };

  const handleRunVerify = async () => {
    setLogs([]);
    try {
      await invoke("run_verify", {
        shftBin: cfg.shft_bin,
        validate: verifyValidate,
      });
    } catch (e) {
      pushLog("err", String(e));
    }
  };

  const handleSelectExport = async (item: LoraExportInfo) => {
    setSelectedExport(item);
    if (!item.has_log) {
      setHistoryMetrics([]);
      return;
    }
    try {
      const rows = await invoke<CsvMetricRow[]>("read_train_log", { csvPath: item.log_path });
      setHistoryMetrics(
        rows.map((r, i) => ({
          globalStep: i + 1,
          epoch: r.epoch,
          step: r.step,
          total_steps: rows.length,
          stage: r.stage,
          loss: r.loss,
          gnorm: r.grad_norm,
          step_sec: r.step_sec,
          tok_per_sec: r.tok_per_sec,
          vram_mib: r.vram_mib,
          nan_skip: false,
        }))
      );
    } catch (e) {
      pushLog("err", String(e));
    }
  };

  const latestMetric = metrics.length > 0 ? metrics[metrics.length - 1] : null;
  const peakTps = useMemo(
    () => (metrics.length > 0 ? Math.max(...metrics.map((m) => m.tok_per_sec)) : 0),
    [metrics]
  );
  const latestEpoch = epochs.length > 0 ? epochs[epochs.length - 1] : null;

  const effBatch = cfg.batch_size * cfg.grad_accum;
  const tokensPerStep = effBatch * cfg.seq_len;
  const stepsPerEpoch = Math.floor(cfg.train_samples / Math.max(1, effBatch));
  const totalSteps = stepsPerEpoch * cfg.epochs;

  const progressPct = useMemo(() => {
    if (!latestMetric || totalSteps === 0) return 0;
    const done = (latestMetric.epoch - 1) * latestMetric.total_steps + latestMetric.step;
    return Math.min(100, (done / Math.max(1, cfg.epochs * latestMetric.total_steps)) * 100);
  }, [latestMetric, totalSteps, cfg.epochs]);

  return (
    <div className="app-shell">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">FT</div>
          <div className="brand-text">
            <h1>FT Studio</h1>
            <span>SHFT v4.0 · Vulkan 1.3</span>
          </div>
        </div>

        <nav className="nav-list">
          <button
            className={`nav-item ${tab === "tune" ? "active" : ""}`}
            onClick={() => setTab("tune")}
          >
            <Sliders size={16} />
            <span>Fine-Tune Studio</span>
          </button>
          <button
            className={`nav-item ${tab === "profiler" ? "active" : ""}`}
            onClick={() => setTab("profiler")}
          >
            <Gauge size={16} />
            <span>GPU Profiler</span>
          </button>
          <button
            className={`nav-item ${tab === "history" ? "active" : ""}`}
            onClick={() => {
              setTab("history");
              refreshExports();
            }}
          >
            <History size={16} />
            <span>Adapters & Logs</span>
          </button>
          <button
            className={`nav-item ${tab === "verify" ? "active" : ""}`}
            onClick={() => setTab("verify")}
          >
            <ShieldCheck size={16} />
            <span>Parity & Validate</span>
          </button>
        </nav>

        <div className="sidebar-gpu">
          <div className="sidebar-gpu-header">
            <span>Vulkan Device</span>
            <div className={`gpu-dot ${gpu ? "" : "off"}`} />
          </div>
          <div className="gpu-name" title={gpu?.gpu_name || gpuError || "Probing..."}>
            {gpu ? gpu.gpu_name : gpuError ? "shft binary not found" : "Detecting GPU..."}
          </div>
          {gpu && (
            <div className="gpu-pills">
              <span className="pill emerald">{gpu.vram_gib} GiB {gpu.is_uma ? "UMA" : "VRAM"}</span>
              <span className="pill cyan">VK {gpu.api_version}</span>
              <span className="pill">WMMA 16³</span>
              <span className="pill">Wave32</span>
            </div>
          )}
          <button
            className="btn"
            style={{ marginTop: 6, padding: "5px 8px", fontSize: 11 }}
            onClick={() => refreshGpu(cfg.shft_bin)}
          >
            <RefreshCw size={12} /> Re-probe GPU
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-area">
        <header className="topbar">
          <div className="topbar-title">
            <h2>
              {tab === "tune" && "Qwen3.5-4B-Base Hybrid Fine-Tuning"}
              {tab === "profiler" && "Vulkan Compute Kernel Profiler"}
              {tab === "history" && "Exported LoRA Adapters & Run History"}
              {tab === "verify" && "Engine Validation & Numerical Verification"}
            </h2>
            <span className="pill">MIT Open Source</span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div className={`status-badge ${running ? "running" : ""}`}>
              {running && <span className="pulse" />}
              <span>{running ? `RUNNING · ${runMode.toUpperCase()}` : "ENGINE IDLE"}</span>
            </div>
            {running && (
              <button className="btn btn-danger" style={{ padding: "5px 11px" }} onClick={handleStop}>
                <Square size={12} fill="currentColor" /> Stop
              </button>
            )}
          </div>
        </header>

        <div className="content-scroll">
          {/* ==================== TAB 1: TUNE ==================== */}
          {tab === "tune" && (
            <>
              <div className="preset-bar">
                {PRESETS.map((p) => (
                  <button
                    key={p.id}
                    className={`preset-btn ${activePreset === p.id ? "active" : ""}`}
                    onClick={() => applyPreset(p)}
                    disabled={running}
                  >
                    <div className="preset-head">
                      <span>{p.name}</span>
                      <span className={`pill ${p.id === "turbo20" || p.id === "ultra27" ? "emerald" : "cyan"}`}>
                        {p.badge}
                      </span>
                    </div>
                    <span className="preset-sub">{p.sub}</span>
                  </button>
                ))}
              </div>

              <div className="tune-grid">
                {/* Left Config Panel */}
                <div className="card">
                  <div className="card-title">
                    <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <Zap size={13} color="#10b981" /> Tuning Configuration
                    </span>
                    <span className="pill">{tokensPerStep.toLocaleString()} tok/step</span>
                  </div>

                  <div className="form-group">
                    <label className="form-label">
                      <span>SHFT Engine Binary</span>
                      <code>{env?.shft_found ? "READY" : "CHECK PATH"}</code>
                    </label>
                    <div className="input-row">
                      <input
                        type="text"
                        value={cfg.shft_bin}
                        onChange={(e) => setCfg({ ...cfg, shft_bin: e.target.value })}
                        disabled={running}
                      />
                      <button className="btn btn-icon" onClick={pickBinary} disabled={running} title="Browse binary">
                        <FolderOpen size={14} />
                      </button>
                    </div>
                  </div>

                  <div className="form-group">
                    <label className="form-label">
                      <span>Base Model Directory (Safetensors)</span>
                    </label>
                    <div className="input-row">
                      <input
                        type="text"
                        value={cfg.model_dir}
                        placeholder="Auto-detect HuggingFace Qwen3.5-4B-Base"
                        onChange={(e) => setCfg({ ...cfg, model_dir: e.target.value })}
                        disabled={running}
                      />
                      <button
                        className="btn btn-icon"
                        onClick={() => pickDirectory("model_dir")}
                        disabled={running}
                      >
                        <FolderOpen size={14} />
                      </button>
                    </div>
                  </div>

                  <div className="grid-2">
                    <div className="form-group">
                      <label className="form-label"><span>Dataset Dir</span></label>
                      <div className="input-row">
                        <input
                          type="text"
                          value={cfg.data_dir}
                          onChange={(e) => setCfg({ ...cfg, data_dir: e.target.value })}
                          disabled={running}
                        />
                        <button
                          className="btn btn-icon"
                          onClick={() => pickDirectory("data_dir")}
                          disabled={running}
                        >
                          <FolderOpen size={13} />
                        </button>
                      </div>
                    </div>
                    <div className="form-group">
                      <label className="form-label"><span>Output Dir</span></label>
                      <div className="input-row">
                        <input
                          type="text"
                          value={cfg.out_dir}
                          onChange={(e) => setCfg({ ...cfg, out_dir: e.target.value })}
                          disabled={running}
                        />
                        <button
                          className="btn btn-icon"
                          onClick={() => pickDirectory("out_dir")}
                          disabled={running}
                        >
                          <FolderOpen size={13} />
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="grid-3">
                    <div className="form-group">
                      <label className="form-label"><span>Seq Len</span></label>
                      <select
                        value={cfg.seq_len}
                        onChange={(e) => setCfg({ ...cfg, seq_len: Number(e.target.value) })}
                        disabled={running}
                      >
                        <option value={128}>128</option>
                        <option value={256}>256</option>
                        <option value={512}>512</option>
                      </select>
                    </div>
                    <div className="form-group">
                      <label className="form-label"><span>Micro-Batch</span></label>
                      <select
                        value={cfg.batch_size}
                        onChange={(e) => setCfg({ ...cfg, batch_size: Number(e.target.value) })}
                        disabled={running}
                      >
                        <option value={1}>B = 1</option>
                        <option value={2}>B = 2</option>
                      </select>
                    </div>
                    <div className="form-group">
                      <label className="form-label"><span>Grad Accum</span></label>
                      <select
                        value={cfg.grad_accum}
                        onChange={(e) => setCfg({ ...cfg, grad_accum: Number(e.target.value) })}
                        disabled={running}
                      >
                        <option value={1}>1</option>
                        <option value={2}>2</option>
                        <option value={4}>4</option>
                        <option value={8}>8</option>
                      </select>
                    </div>
                  </div>

                  <div className="grid-3">
                    <div className="form-group">
                      <label className="form-label"><span>Epochs</span></label>
                      <input
                        type="number"
                        min={1}
                        max={20}
                        value={cfg.epochs}
                        onChange={(e) => setCfg({ ...cfg, epochs: Math.max(1, Number(e.target.value)) })}
                        disabled={running}
                      />
                    </div>
                    <div className="form-group">
                      <label className="form-label"><span>Train N</span></label>
                      <input
                        type="number"
                        min={4}
                        max={10000}
                        step={4}
                        value={cfg.train_samples}
                        onChange={(e) => setCfg({ ...cfg, train_samples: Number(e.target.value) })}
                        disabled={running}
                      />
                    </div>
                    <div className="form-group">
                      <label className="form-label"><span>Val N</span></label>
                      <input
                        type="number"
                        min={2}
                        max={1000}
                        step={2}
                        value={cfg.val_samples}
                        onChange={(e) => setCfg({ ...cfg, val_samples: Number(e.target.value) })}
                        disabled={running}
                      />
                    </div>
                  </div>

                  <div className="form-group">
                    <label className="form-label">
                      <span>Learning Rate (Cosine Decay)</span>
                      <code>{cfg.lr.toExponential(1)}</code>
                    </label>
                    <input
                      type="number"
                      step="0.00005"
                      value={cfg.lr}
                      onChange={(e) => setCfg({ ...cfg, lr: Number(e.target.value) })}
                      disabled={running}
                    />
                  </div>

                  <div className="toggle-row">
                    <span>SHFT 2-Stage Prefix Freeze + IRM Cache</span>
                    <input
                      type="checkbox"
                      checked={cfg.use_fmr_2stage}
                      onChange={(e) => setCfg({ ...cfg, use_fmr_2stage: e.target.checked })}
                      disabled={running}
                    />
                  </div>

                  {cfg.use_fmr_2stage && (
                    <div className="form-group">
                      <label className="form-label">
                        <span>Stage 2 Frozen Prefix Layers</span>
                        <code>
                          {cfg.prefix_freeze} / 32 ({Math.round((cfg.prefix_freeze / 32) * 100)}%)
                        </code>
                      </label>
                      <input
                        type="range"
                        min={4}
                        max={28}
                        step={4}
                        value={cfg.prefix_freeze}
                        onChange={(e) => {
                          setActivePreset("custom");
                          setCfg({ ...cfg, prefix_freeze: Number(e.target.value) });
                        }}
                        disabled={running}
                      />
                    </div>
                  )}

                  <div className="toggle-row">
                    <span>Fixed-Cap Parallel Bitonic Top-k LoRA</span>
                    <input
                      type="checkbox"
                      checked={cfg.use_topk}
                      onChange={(e) => setCfg({ ...cfg, use_topk: e.target.checked })}
                      disabled={running}
                    />
                  </div>

                  {cfg.use_topk && (
                    <div className="form-group">
                      <label className="form-label">
                        <span>Top-k Token Capacity / Seq</span>
                        <code>
                          {cfg.topk_capacity} / {cfg.seq_len} (
                          {Math.round((cfg.topk_capacity / Math.max(1, cfg.seq_len)) * 100)}%)
                        </code>
                      </label>
                      <input
                        type="range"
                        min={64}
                        max={cfg.seq_len}
                        step={64}
                        value={Math.min(cfg.topk_capacity, cfg.seq_len)}
                        onChange={(e) => setCfg({ ...cfg, topk_capacity: Number(e.target.value) })}
                        disabled={running}
                      />
                    </div>
                  )}

                  <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
                    <button
                      className="btn btn-primary"
                      style={{ flex: 1, padding: "10px 16px" }}
                      onClick={handleStartTraining}
                      disabled={running}
                    >
                      <Play size={14} fill="currentColor" /> Start Fine-Tuning
                    </button>
                    {running && (
                      <button className="btn btn-danger" onClick={handleStop}>
                        <Square size={14} fill="currentColor" />
                      </button>
                    )}
                  </div>
                </div>

                {/* Right Live Telemetry Column */}
                <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  {/* 4 KPI Cards */}
                  <div className="kpi-grid">
                    <div className="kpi-card">
                      <span className="kpi-label">Throughput</span>
                      <span className="kpi-value" style={{ color: "#34d399" }}>
                        {latestMetric ? `${latestMetric.tok_per_sec.toFixed(0)}` : "—"}
                      </span>
                      <span className="kpi-sub">
                        {latestMetric
                          ? `tok/s · ${(latestMetric.tok_per_sec / BASELINE_TPS).toFixed(1)}× vs v2.0`
                          : `peak: ${peakTps > 0 ? peakTps.toFixed(0) : "—"} tok/s`}
                      </span>
                    </div>

                    <div className="kpi-card">
                      <span className="kpi-label">Train Loss</span>
                      <span className="kpi-value" style={{ color: "#22d3ee" }}>
                        {latestMetric ? latestMetric.loss.toFixed(4) : "—"}
                      </span>
                      <span className="kpi-sub">
                        {latestMetric ? `gnorm ${latestMetric.gnorm.toFixed(3)} · ${latestMetric.stage.replace("_", " ")}` : "Waiting to start"}
                      </span>
                    </div>

                    <div className="kpi-card">
                      <span className="kpi-label">Validation PPL</span>
                      <span className="kpi-value" style={{ color: "#fbbf24" }}>
                        {latestEpoch
                          ? latestEpoch.val_ppl.toFixed(2)
                          : evalBefore
                            ? evalBefore.val_ppl.toFixed(2)
                            : "—"}
                      </span>
                      <span className="kpi-sub">
                        {evalBefore && latestEpoch
                          ? `Before ${evalBefore.val_ppl.toFixed(2)} → ${latestEpoch.val_ppl.toFixed(2)}`
                          : evalBefore
                            ? `Baseline PPL: ${evalBefore.val_ppl.toFixed(2)}`
                            : "Held-out eval"}
                      </span>
                    </div>

                    <div className="kpi-card">
                      <span className="kpi-label">GPU Memory</span>
                      <span className="kpi-value">
                        {latestMetric ? `${(latestMetric.vram_mib / 1024).toFixed(1)}G` : "—"}
                      </span>
                      <span className="kpi-sub">
                        {gpu ? `of ${gpu.vram_gib} GiB ${gpu.is_uma ? "UMA" : "VRAM"}` : "AMD UMA"}
                      </span>
                    </div>
                  </div>

                  {/* Progress + Charts */}
                  <div className="card">
                    <div className="card-title">
                      <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <Activity size={13} color="#06b6d4" /> Live Training Telemetry
                      </span>
                      <span className="pill emerald">
                        {latestMetric
                          ? `Epoch ${latestMetric.epoch}/${cfg.epochs} · Step ${latestMetric.step}/${latestMetric.total_steps}`
                          : `${stepsPerEpoch} steps/epoch · ${totalSteps} total`}
                      </span>
                    </div>

                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${progressPct}%` }} />
                    </div>

                    <div className="charts-row">
                      <MetricChart
                        title="Training Loss"
                        data={metrics}
                        valueKey="loss"
                        color="#06b6d4"
                      />
                      <MetricChart
                        title="Throughput (tok/s)"
                        data={metrics}
                        valueKey="tok_per_sec"
                        color="#10b981"
                        unit=" tok/s"
                        referenceLine={{ value: 1382, label: "20× target", color: "#f59e0b" }}
                      />
                    </div>
                  </div>

                  {/* 32-Layer Hybrid Architecture FMR Map */}
                  <div className="card">
                    <div className="card-title">
                      <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <Layers size={13} color="#10b981" /> 32-Layer Qwen3.5 Hybrid Freeze Map (24 ΔNet + 8 GQA)
                      </span>
                      <div style={{ display: "flex", gap: 6 }}>
                        <span className="pill">Frozen (IRM Skip)</span>
                        <span className="pill amber">Partial r=4</span>
                        <span className="pill emerald">Active r=16</span>
                      </div>
                    </div>
                    <LayerHeatmap
                      layers={fmrLayers}
                      previewPrefixFreeze={cfg.prefix_freeze}
                      useFmr={cfg.use_fmr_2stage}
                      isLiveLocked={fmrLayers.length > 0}
                    />
                  </div>

                  {/* Live Console */}
                  <div className="card">
                    <div className="card-title">
                      <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <Terminal size={13} /> Engine Output Stream
                      </span>
                      <button
                        className="btn"
                        style={{ padding: "3px 8px", fontSize: 11 }}
                        onClick={() => setLogs([])}
                      >
                        <Trash2 size={11} /> Clear
                      </button>
                    </div>
                    <div className="console-box">
                      {logs.length === 0 ? (
                        <div className="log-line" style={{ color: "#475569" }}>
                          Ready. Configure parameters on the left and click "Start Fine-Tuning" to launch SHFT on your Vulkan GPU.
                        </div>
                      ) : (
                        logs.map((l) => (
                          <div key={l.id} className={`log-line ${l.level}`}>
                            {l.text}
                          </div>
                        ))
                      )}
                      <div ref={consoleEndRef} />
                    </div>
                  </div>
                </div>
              </div>
            </>
          )}

          {/* ==================== TAB 2: PROFILER ==================== */}
          {tab === "profiler" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div className="card">
                <div className="card-title">
                  <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <Cpu size={14} color="#06b6d4" /> Vulkan Hardware Capabilities
                  </span>
                  <button className="btn" onClick={() => refreshGpu(cfg.shft_bin)}>
                    <RefreshCw size={12} /> Refresh Probe
                  </button>
                </div>
                {gpu ? (
                  <div className="grid-3">
                    <div className="kpi-card">
                      <span className="kpi-label">Device</span>
                      <span style={{ fontWeight: 600, fontSize: 13 }}>{gpu.gpu_name}</span>
                      <span className="kpi-sub">Vulkan API {gpu.api_version}</span>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Memory Architecture</span>
                      <span style={{ fontWeight: 600, fontSize: 13 }}>
                        {gpu.vram_gib} GiB {gpu.is_uma ? "Unified (UMA)" : "Dedicated"}
                      </span>
                      <span className="kpi-sub">{gpu.queues}</span>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Matrix & Subgroup ISA</span>
                      <span style={{ fontWeight: 600, fontSize: 13 }}>{gpu.coop_matrix}</span>
                      <span className="kpi-sub">{gpu.subgroup_size}</span>
                    </div>
                  </div>
                ) : (
                  <div style={{ color: "var(--text-muted)" }}>No GPU detected yet. Verify `shft` binary path.</div>
                )}
              </div>

              <div className="card">
                <div className="card-title">
                  <span>GPU Timestamp2 Kernel Breakdown (`qwen35-profile`)</span>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <select
                      style={{ width: 92 }}
                      value={profSeq}
                      onChange={(e) => setProfSeq(Number(e.target.value))}
                      disabled={running}
                    >
                      <option value={256}>S = 256</option>
                      <option value={512}>S = 512</option>
                    </select>
                    <select
                      style={{ width: 88 }}
                      value={profBatch}
                      onChange={(e) => setProfBatch(Number(e.target.value))}
                      disabled={running}
                    >
                      <option value={1}>B = 1</option>
                      <option value={2}>B = 2</option>
                    </select>
                    <button className="btn btn-primary" onClick={handleRunProfile} disabled={running}>
                      <Gauge size={14} /> Run Kernel Profiler
                    </button>
                  </div>
                </div>

                {profile ? (
                  <>
                    <div className="kpi-grid">
                      <div className="kpi-card">
                        <span className="kpi-label">MLP WMMA Compute</span>
                        <span className="kpi-value" style={{ color: "#22d3ee" }}>
                          {profile.mlp_tflops.toFixed(1)} TFLOPS
                        </span>
                        <span className="kpi-sub">{profile.mlp_gemm_ms.toFixed(2)} ms / 3× GEMM</span>
                      </div>
                      <div className="kpi-card">
                        <span className="kpi-label">Est. Stage 1 (32L)</span>
                        <span className="kpi-value">{profile.est_s1_tps.toFixed(0)} tok/s</span>
                        <span className="kpi-sub">{profile.est_s1_ms.toFixed(0)} ms / micro-step</span>
                      </div>
                      <div className="kpi-card">
                        <span className="kpi-label">Est. Stage 2 (16L)</span>
                        <span className="kpi-value" style={{ color: "#34d399" }}>
                          {profile.est_s2_tps.toFixed(0)} tok/s
                        </span>
                        <span className="kpi-sub">{profile.est_s2_ms.toFixed(0)} ms / micro-step</span>
                      </div>
                      <div className="kpi-card">
                        <span className="kpi-label">Device VRAM</span>
                        <span className="kpi-value">{profile.vram_gib.toFixed(2)} GiB</span>
                        <span className="kpi-sub">Zero-Recompute Activations</span>
                      </div>
                    </div>

                    <div style={{ display: "flex", flexDirection: "column", gap: 9, marginTop: 6 }}>
                      {[
                        { label: "MLP 3× GEMM Fwd (WMMA)", val: profile.mlp_gemm_ms, max: 40, color: "#06b6d4" },
                        { label: "DeltaNet Recur Fwd", val: profile.delta_fwd_ms, max: 40, color: "#10b981" },
                        { label: "DeltaNet Recur Bwd (Wave32)", val: profile.delta_bwd_ms, max: 40, color: "#34d399" },
                        { label: "Zero-Spill GQA Fwd", val: profile.gqa_fwd_ms, max: 40, color: "#818cf8" },
                        { label: "Zero-Spill GQA Bwd", val: profile.gqa_bwd_ms, max: 40, color: "#a78bfa" },
                        { label: "4× LoRA Bwd (Split-T)", val: profile.lora_bwd_ms, max: 40, color: "#f59e0b" },
                        { label: "248K LM Head + FP16 CE", val: profile.lm_head_ms, max: 180, color: "#fb7185" },
                      ].map((row) => (
                        <div className="bar-row" key={row.label}>
                          <span style={{ color: "var(--text-secondary)" }}>{row.label}</span>
                          <div className="bar-track">
                            <div
                              className="bar-fill"
                              style={{
                                width: `${Math.min(100, (row.val / row.max) * 100)}%`,
                                background: row.color,
                              }}
                            />
                          </div>
                          <span className="bar-val">{row.val.toFixed(2)} ms</span>
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div style={{ color: "var(--text-muted)", padding: "12px 0" }}>
                    Click "Run Kernel Profiler" to measure real Vulkan GPU timestamp2 timings for every Qwen3.5 kernel.
                  </div>
                )}

                <div className="console-box" style={{ height: 180 }}>
                  {logs.map((l) => (
                    <div key={l.id} className={`log-line ${l.level}`}>
                      {l.text}
                    </div>
                  ))}
                  <div ref={consoleEndRef} />
                </div>
              </div>
            </div>
          )}

          {/* ==================== TAB 3: HISTORY & ADAPTERS ==================== */}
          {tab === "history" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div className="card">
                <div className="card-title">
                  <span>Exported LoRA Checkpoints ({exportsList.length} found)</span>
                  <button className="btn" onClick={refreshExports}>
                    <RefreshCw size={12} /> Rescan
                  </button>
                </div>

                {exportsList.length === 0 ? (
                  <div style={{ color: "var(--text-muted)" }}>
                    No LoRA exports found yet. Run a training job from the Fine-Tune Studio tab.
                  </div>
                ) : (
                  <div className="export-grid">
                    {exportsList.map((item) => (
                      <div
                        key={item.dir}
                        className={`export-card ${selectedExport?.dir === item.dir ? "selected" : ""}`}
                        onClick={() => handleSelectExport(item)}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                          <strong style={{ fontFamily: "var(--font-mono)", fontSize: 13 }}>{item.name}</strong>
                          <span className="pill emerald">{item.weights_mb.toFixed(1)} MiB</span>
                        </div>
                        <div className="gpu-pills">
                          <span className="pill cyan">Active: {item.active_layers}L</span>
                          <span className="pill">Frozen: {item.frozen_layers}L</span>
                          <span className="pill">r_max={item.lora_r_max}</span>
                          <span className="pill">α={item.lora_alpha}</span>
                        </div>
                        <span style={{ fontSize: 11, color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
                          {item.has_log ? "Click to inspect train_log.csv curves" : "No CSV log"}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {selectedExport && historyMetrics.length > 0 && (
                <div className="card">
                  <div className="card-title">
                    <span>Run Telemetry — {selectedExport.name}</span>
                    <span className="pill emerald">
                      Peak {Math.max(...historyMetrics.map((m) => m.tok_per_sec)).toFixed(1)} tok/s
                    </span>
                  </div>
                  <div className="charts-row">
                    <MetricChart
                      title="Historical Train Loss"
                      data={historyMetrics}
                      valueKey="loss"
                      color="#06b6d4"
                    />
                    <MetricChart
                      title="Historical Throughput (tok/s)"
                      data={historyMetrics}
                      valueKey="tok_per_sec"
                      color="#10b981"
                      unit=" tok/s"
                      referenceLine={{ value: 1382, label: "20× target", color: "#f59e0b" }}
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ==================== TAB 4: VERIFY ==================== */}
          {tab === "verify" && (
            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <CheckCircle2 size={14} color="#10b981" /> Vulkan Validation & Numerical Sanity Check
                </span>
                <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                    <input
                      type="checkbox"
                      checked={verifyValidate}
                      onChange={(e) => setVerifyValidate(e.target.checked)}
                      disabled={running}
                    />
                    Enable Vulkan Validation Layers (`--validate`)
                  </label>
                  <button className="btn btn-primary" onClick={handleRunVerify} disabled={running}>
                    <ShieldCheck size={14} /> Run Engine Verify
                  </button>
                </div>
              </div>

              <p style={{ color: "var(--text-secondary)", fontSize: 12.5 }}>
                Executes an end-to-end 3-step LoRA forward + backward + AdamW pass through the Vulkan 1.3 compute
                pipeline and checks for zero Vulkan Validation Layer errors. Dumps tensors to{" "}
                <code style={{ fontFamily: "var(--font-mono)", color: "#34d399" }}>verify_dump/</code> for optional
                PyTorch parity checks via{" "}
                <code style={{ fontFamily: "var(--font-mono)" }}>python scripts/verify_pytorch.py e2e verify_dump</code>.
              </p>

              <div className="console-box" style={{ height: 360 }}>
                {logs.map((l) => (
                  <div key={l.id} className={`log-line ${l.level}`}>
                    {l.text}
                  </div>
                ))}
                <div ref={consoleEndRef} />
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
