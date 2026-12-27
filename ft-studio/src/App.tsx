import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  Play,
  RefreshCw,
  Sliders,
  Square,
  Thermometer,
} from "lucide-react";
import { SimpleLineChart } from "./components/Charts";
import type {
  BenchmarkModelSummary,
  EnvInfo,
  EpochSummary,
  ExportResult,
  GpuInfo,
  LocalModelInfo,
  LogEntry,
  MetricPoint,
  SystemTelemetry,
  TelemetryPoint,
} from "./types";

type Tab = "tune" | "monitor";
type CompletionStage = "idle" | "ask_bench" | "running_bench" | "bench_done" | "export" | "exported";

const EXPORT_FORMATS = [
  { id: "gguf", quant: "Q4_K_M", name: "GGUF Q4_K_M", desc: "バランス重視・推奨（約4.8 bit）" },
  { id: "gguf", quant: "Q4_0", name: "GGUF Q4_0", desc: "高速・省メモリ（4.0 bit）" },
  { id: "gguf", quant: "Q5_K_M", name: "GGUF Q5_K_M", desc: "高品質量子化（約5.7 bit）" },
  { id: "gguf", quant: "Q6_K", name: "GGUF Q6_K", desc: "高精度（約6.6 bit）" },
  { id: "gguf", quant: "Q8_0", name: "GGUF Q8_0", desc: "ほぼ無劣化（8.0 bit）" },
  { id: "gguf", quant: "BF16", name: "GGUF BF16", desc: "統合済みフル精度（BF16）" },
  { id: "safetensors", quant: "LoRA_FP32", name: "Safetensors (LoRA)", desc: "PEFT互換アダプタのみ" },
  { id: "safetensors", quant: "Merged_BF16", name: "Safetensors (統合済み)", desc: "ベース重みにマージ" },
];

function formatDuration(sec: number): string {
  if (!isFinite(sec) || sec <= 0) return "--";
  const s = Math.round(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}時間${m}分`;
  if (m > 0) return `${m}分${r}秒`;
  return `${r}秒`;
}

export default function App() {
  const [tab, setTab] = useState<Tab>("tune");
  const [env, setEnv] = useState<EnvInfo | null>(null);
  const [gpu, setGpu] = useState<GpuInfo | null>(null);
  const [probing, setProbing] = useState(false);

  // Form state
  const [projectName, setProjectName] = useState("qwen35-sft-run");
  const [projectFolder, setProjectFolder] = useState("");
  const [modelPath, setModelPath] = useState("");
  const [localModels, setLocalModels] = useState<LocalModelInfo[]>([]);
  const [modelValid, setModelValid] = useState<LocalModelInfo | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [datasetPath, setDatasetPath] = useState("");
  const [contextLen, setContextLen] = useState(512);
  const [epochs, setEpochs] = useState(2);
  const [lr, setLr] = useState(0.0002);

  // SHFT settings
  const [useFmr2Stage, setUseFmr2Stage] = useState(true);
  const [prefixFreeze, setPrefixFreeze] = useState(0); // 0 = auto dynamic
  const [useTopk, setUseTopk] = useState(true);
  const [topkRatio, setTopkRatio] = useState(75);
  const [batchSize, setBatchSize] = useState(1);
  const [gradAccum, setGradAccum] = useState(4);
  const [trainSamples, setTrainSamples] = useState(128);
  const [valSamples, setValSamples] = useState(32);

  // Training state
  const [running, setRunning] = useState(false);
  const [preparing, setPreparing] = useState(false);
  const [metrics, setMetrics] = useState<MetricPoint[]>([]);
  const [epochsDone, setEpochsDone] = useState<EpochSummary[]>([]);
  const [evalBefore, setEvalBefore] = useState<{ val_loss: number; val_ppl: number } | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const logIdRef = useRef(0);
  const logBoxRef = useRef<HTMLDivElement>(null);
  const exportedRef = useRef(false);

  // Post-training flow
  const [completionStage, setCompletionStage] = useState<CompletionStage>("idle");
  const [benchResults, setBenchResults] = useState<Record<string, BenchmarkModelSummary> | null>(null);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [selectedExport, setSelectedExport] = useState(0);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);
  const [lastOutDir, setLastOutDir] = useState("");

  // System telemetry
  const [telemetry, setTelemetry] = useState<SystemTelemetry | null>(null);
  const [telHistory, setTelHistory] = useState<TelemetryPoint[]>([]);
  const telIdxRef = useRef(0);

  const pushLog = (level: LogEntry["level"], text: string) => {
    const id = ++logIdRef.current;
    setLogs((prev) => [...prev.slice(-299), { id, level, text }]);
  };

  // Init env + probe GPU (keep initial path fields empty so dummy placeholders are shown)
  useEffect(() => {
    (async () => {
      try {
        const e = await invoke<EnvInfo>("detect_environment");
        setEnv(e);
        invoke<LocalModelInfo[]>("scan_local_models")
          .then((list) => setLocalModels(list))
          .catch(() => {});
        if (e.shft_found) {
          setProbing(true);
          try {
            const g = await invoke<GpuInfo>("probe_gpu", { shftBin: e.shft_bin });
            setGpu(g);
          } finally {
            setProbing(false);
          }
        }
      } catch (err) {
        pushLog("err", `初期化エラー: ${String(err)}`);
      }
    })();
  }, []);

  // Real-time pre-flight check whenever modelPath changes
  useEffect(() => {
    const trimmed = modelPath.trim();
    if (!trimmed) {
      setModelValid(null);
      setModelError(null);
      return;
    }
    let active = true;
    const t = window.setTimeout(async () => {
      try {
        const info = await invoke<LocalModelInfo>("validate_model_path", { path: trimmed });
        if (!active) return;
        setModelValid(info);
        setModelError(null);
      } catch (err) {
        if (!active) return;
        setModelValid(null);
        setModelError(String(err));
      }
    }, 200);
    return () => {
      active = false;
      window.clearTimeout(t);
    };
  }, [modelPath]);

  // Poll real-time telemetry without overlap (async non-blocking backend)
  useEffect(() => {
    let active = true;
    let inFlight = false;
    const poll = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const t = await invoke<SystemTelemetry>("get_system_telemetry");
        if (!active) return;
        setTelemetry(t);
        const idx = ++telIdxRef.current;
        const now = new Date();
        const label = `${String(now.getMinutes()).padStart(2, "0")}:${String(now.getSeconds()).padStart(2, "0")}`;
        setTelHistory((prev) => [...prev.slice(-59), { ...t, idx, label }]);
      } catch {
        // ignore transient poll errors
      } finally {
        inFlight = false;
      }
    };
    const initTimer = window.setTimeout(poll, 400);
    const id = window.setInterval(poll, 3500);
    return () => {
      active = false;
      window.clearTimeout(initTimer);
      window.clearInterval(id);
    };
  }, []);

  // Listen to Tauri streaming events
  useEffect(() => {
    const unlisteners: Array<() => void> = [];
    (async () => {
      unlisteners.push(
        await listen<{ level: LogEntry["level"]; text: string }>("shft-log", (ev) => {
          pushLog(ev.payload.level, ev.payload.text);
        })
      );
      unlisteners.push(
        await listen<Omit<MetricPoint, "globalStep">>("shft-metric", (ev) => {
          setMetrics((prev) => [...prev, { ...ev.payload, globalStep: prev.length + 1 }]);
        })
      );
      unlisteners.push(
        await listen<EpochSummary>("shft-epoch", (ev) => {
          setEpochsDone((prev) => [...prev, ev.payload]);
        })
      );
      unlisteners.push(
        await listen<boolean>("shft-exported", () => {
          exportedRef.current = true;
        })
      );
      unlisteners.push(
        await listen<{ val_loss: number; val_ppl: number }>("shft-eval-before", (ev) => {
          setEvalBefore(ev.payload);
        })
      );
      unlisteners.push(
        await listen<{ running: boolean; mode: string; exit_code: number | null; exported?: boolean }>("shft-status", (ev) => {
          setRunning(ev.payload.running);
          if (ev.payload.running) {
            setPreparing(false);
          }
          if (!ev.payload.running && ev.payload.mode === "train") {
            setPreparing(false);
            if (ev.payload.exit_code === 0 && (ev.payload.exported || exportedRef.current)) {
              setCompletionStage("ask_bench");
              pushLog("success", "チューニングが完了しました。");
            } else if (ev.payload.exit_code === 0) {
              pushLog("warn", "学習ステップが実行されずに終了しました（データ件数・コンテキスト設定を確認してください）。");
            } else {
              pushLog("warn", `プロセス終了 (code=${ev.payload.exit_code ?? -1})`);
            }
          }
        })
      );
    })();
    return () => {
      unlisteners.forEach((u) => u());
    };
  }, []);

  useEffect(() => {
    if (logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [logs]);

  // Derived stats: Exact Progress, ETA & Overfitting detection
  const latestMetric = metrics.length > 0 ? metrics[metrics.length - 1] : null;
  const stepsPerEpochActual = latestMetric?.total_steps
    ? latestMetric.total_steps
    : Math.max(1, Math.floor(trainSamples / Math.max(1, batchSize * gradAccum)));
  const totalEstimatedSteps = stepsPerEpochActual * Math.max(1, epochs);

  const completedSteps = useMemo(() => {
    if (!latestMetric) return 0;
    return Math.min(
      totalEstimatedSteps,
      Math.max(0, (latestMetric.epoch - 1) * stepsPerEpochActual + latestMetric.step)
    );
  }, [latestMetric, stepsPerEpochActual, totalEstimatedSteps]);

  const progressPct = useMemo(() => {
    if (completionStage !== "idle") return 100;
    if (!latestMetric) return 0;
    return Math.min(100, (completedSteps / Math.max(1, totalEstimatedSteps)) * 100);
  }, [completionStage, latestMetric, completedSteps, totalEstimatedSteps]);

  const etaSeconds = useMemo(() => {
    if (!running || metrics.length === 0) return 0;
    const recent = metrics.slice(-8);
    const avgSec = recent.reduce((a, b) => a + b.step_sec, 0) / recent.length;
    const rem = Math.max(0, totalEstimatedSteps - completedSteps);
    return rem * avgSec;
  }, [running, metrics, totalEstimatedSteps, completedSteps]);

  const overfitWarning = useMemo<string | null>(() => {
    if (epochsDone.length >= 2) {
      const prev = epochsDone[epochsDone.length - 2];
      const cur = epochsDone[epochsDone.length - 1];
      const bestVal = Math.min(...epochsDone.map((e) => e.val_loss));
      if (
        cur.val_loss > prev.val_loss + 0.08 &&
        cur.val_loss > bestVal + 0.10 &&
        cur.avg_train_loss < prev.avg_train_loss - 0.03
      ) {
        return `過学習の兆候を検知しました（検証 Loss: ${prev.val_loss.toFixed(4)} → ${cur.val_loss.toFixed(4)} 上昇、学習 Loss: ${prev.avg_train_loss.toFixed(4)} → ${cur.avg_train_loss.toFixed(4)} 低下）。エポック数・学習率の引き下げを検討してください。`;
      }
    }
    if (evalBefore && epochsDone.length >= 1) {
      const latest = epochsDone[epochsDone.length - 1];
      if (latest.val_loss > evalBefore.val_loss + 0.15) {
        return `過学習の警告：検証 Loss が学習前（${evalBefore.val_loss.toFixed(4)}）より悪化（${latest.val_loss.toFixed(4)}）しています。`;
      }
    }
    if (metrics.length >= 16) {
      const early = metrics.slice(0, 4).reduce((a, b) => a + b.loss, 0) / 4;
      const tail = metrics.slice(-4).reduce((a, b) => a + b.loss, 0) / 4;
      const maxGnorm = Math.max(...metrics.slice(-5).map((m) => m.gnorm));
      if (tail > early * 1.35 && maxGnorm > 10.0) {
        return `学習不安定・発散の警告：Loss 上昇および勾配ノルムの増大（${maxGnorm.toFixed(2)}）を検知しました。`;
      }
    }
    return null;
  }, [epochsDone, evalBefore, metrics]);

  const handleRefreshGpu = async () => {
    if (!env?.shft_bin) return;
    setProbing(true);
    try {
      const g = await invoke<GpuInfo>("probe_gpu", { shftBin: env.shft_bin });
      setGpu(g);
    } catch (err) {
      pushLog("err", `デバイス再検出エラー: ${String(err)}`);
    } finally {
      setProbing(false);
    }
  };

  const pickModel = async () => {
    const sel = await open({
      title: "モデルファイル (.safetensors) を選択",
      multiple: false,
      directory: false,
      filters: [{ name: "Safetensors モデル", extensions: ["safetensors"] }],
    });
    if (typeof sel === "string") setModelPath(sel);
  };

  const pickDataset = async () => {
    const sel = await open({
      title: "データセット (.json / .jsonl) を選択",
      multiple: false,
      directory: false,
      filters: [{ name: "JSON / JSONL", extensions: ["json", "jsonl"] }],
    });
    if (typeof sel === "string") setDatasetPath(sel);
  };

  const pickProjectFolder = async () => {
    const sel = await open({
      title: "プロジェクトフォルダを選択",
      multiple: false,
      directory: true,
    });
    if (typeof sel === "string") setProjectFolder(sel);
  };

  const pickModelDir = async () => {
    const sel = await open({
      title: "モデルフォルダ (Safetensors) を選択",
      multiple: false,
      directory: true,
    });
    if (typeof sel === "string") setModelPath(sel);
  };

  const handleStart = async () => {
    if (!env?.shft_bin) {
      pushLog("err", "shft バイナリが見つかりません。build を実行してください。");
      return;
    }
    if (!modelPath.trim() || !datasetPath.trim() || !projectFolder.trim()) {
      pushLog("warn", "プロジェクトフォルダ・モデルパス・データセットを選択してください。");
      return;
    }
    const clampedCtx = Math.max(512, Math.min(262144, Number(contextLen) || 512));
    setContextLen(clampedCtx);
    setPreparing(true);
    exportedRef.current = false;

    try {
      const fullOut = await invoke<string>("prepare_project_dir", {
        projectDir: projectFolder || env.default_out_dir,
        projectName,
      });
      setLastOutDir(fullOut);
      setMetrics([]);
      setEpochsDone([]);
      setEvalBefore(null);
      setBenchResults(null);
      setBenchError(null);
      setExportResult(null);
      setCompletionStage("idle");
      setLogs([]);

      const topkCap = Math.max(64, Math.floor(((clampedCtx * topkRatio) / 100) / 64) * 64);

      await invoke("start_training", {
        cfg: {
          shft_bin: env.shft_bin,
          model_dir: modelPath,
          data_dir: datasetPath,
          out_dir: fullOut,
          seq_len: clampedCtx,
          batch_size: batchSize,
          grad_accum: gradAccum,
          epochs,
          train_samples: trainSamples,
          val_samples: valSamples,
          lr,
          prefix_freeze: prefixFreeze,
          topk_capacity: topkCap,
          use_fmr_2stage: useFmr2Stage,
          use_topk: useTopk,
          validate: false,
        },
      });
      setRunning(true);
      setPreparing(false);
      pushLog("info", `チューニングを開始しました: ${fullOut}`);
    } catch (err) {
      setPreparing(false);
      setRunning(false);
      pushLog("err", `開始エラー: ${String(err)}`);
    }
  };

  const handleStop = async () => {
    try {
      await invoke("stop_process");
      setRunning(false);
      pushLog("warn", "チューニングを停止しました。");
    } catch (err) {
      pushLog("err", `停止エラー: ${String(err)}`);
    }
  };

  const handleRunBenchmark = async () => {
    setCompletionStage("running_bench");
    setBenchError(null);
    try {
      const res = await invoke<Record<string, BenchmarkModelSummary>>("run_benchmark_script", {
        outDir: lastOutDir,
        dataDir: datasetPath,
      });
      setBenchResults(res);
      setCompletionStage("bench_done");
    } catch (err) {
      setBenchError(String(err));
      setCompletionStage("bench_done");
    }
  };

  const handleExport = async () => {
    const fmt = EXPORT_FORMATS[selectedExport];
    setExporting(true);
    setExportError(null);
    setExportResult(null);
    pushLog("info", `エクスポート開始: ${fmt.name} ...`);
    try {
      const res = await invoke<ExportResult>("export_adapter_package", {
        projectDir: lastOutDir || projectFolder,
        format: fmt.id,
        quant: fmt.quant,
      });
      setExportResult(res);
      setCompletionStage("exported");
      pushLog("success", `${res.message} -> ${res.output_path}`);
    } catch (err) {
      const msg = String(err);
      setExportError(msg);
      pushLog("err", msg);
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="app-shell">
      {/* Minimal Sidebar: ONLY チューニング & モニター (No logo, No device card) */}
      <aside className="sidebar">
        <button
          className={`nav-item ${tab === "tune" ? "active" : ""}`}
          onClick={() => setTab("tune")}
        >
          <Sliders size={17} />
          <span>チューニング</span>
        </button>
        <button
          className={`nav-item ${tab === "monitor" ? "active" : ""}`}
          onClick={() => setTab("monitor")}
        >
          <Activity size={17} />
          <span>モニター</span>
        </button>
      </aside>

      <main className="main">
        {tab === "tune" ? (
          <>
            <header className="page-header">
              <div>
                <h1 className="page-title">チューニング</h1>
                <p className="page-subtitle">SHFT（SparseHybrid Fine Tuning）学習設定・実行・評価・エクスポート</p>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                {running ? (
                  <span className="badge badge-blue">実行中</span>
                ) : (
                  <span className="badge">待機中</span>
                )}
              </div>
            </header>

            <div className="tune-grid">
              {/* Left / Main Column */}
              <div className="stack">
                {/* Project & Paths */}
                <section className="card">
                  <h2 className="card-title">
                    <span>プロジェクト・ファイル設定</span>
                  </h2>
                  <div className="stack" style={{ gap: 12 }}>
                    <div className="form-grid-2">
                      <div className="field">
                        <label>プロジェクト名</label>
                        <input
                          type="text"
                          value={projectName}
                          onChange={(e) => setProjectName(e.target.value)}
                          placeholder="my-model-sft"
                        />
                      </div>
                      <div className="field">
                        <label>プロジェクトフォルダ（保存先）</label>
                        <div className="input-row">
                          <input
                            type="text"
                            className="mono-input"
                            value={projectFolder}
                            onChange={(e) => setProjectFolder(e.target.value)}
                            placeholder="C:/path/to/projects"
                          />
                          <button className="btn" onClick={pickProjectFolder}>
                            <FolderOpen size={14} /> 選択
                          </button>
                        </div>
                      </div>
                    </div>

                    <div className="field">
                      <label>モデルパス (Safetensors ファイル / フォルダ)</label>
                      <select
                        value={localModels.some((m) => m.path === modelPath) ? modelPath : ""}
                        onChange={(e) => {
                          if (e.target.value) setModelPath(e.target.value);
                        }}
                        style={{ marginBottom: 6 }}
                      >
                        <option value="">
                          {localModels.length > 0
                            ? "検出済みの完全なモデルから選択…"
                            : "自動検出された完全なモデルはありません（下で指定してください）"}
                        </option>
                        {localModels.map((m) => (
                          <option key={m.path} value={m.path}>
                            {m.name} ({m.shards}シャード / {m.size_gb.toFixed(1)} GiB)
                          </option>
                        ))}
                      </select>
                      <div className="input-row">
                        <input
                          type="text"
                          className="mono-input"
                          value={modelPath}
                          onChange={(e) => setModelPath(e.target.value)}
                          placeholder="C:/models/model.safetensors または Safetensorsフォルダ"
                        />
                        <button className="btn" onClick={pickModel}>
                          <FolderOpen size={14} /> Safetensors
                        </button>
                        <button className="btn" onClick={pickModelDir}>
                          <FolderOpen size={14} /> フォルダ
                        </button>
                      </div>
                      {modelValid && (
                        <span className="field-hint" style={{ color: "#166534", fontWeight: 600 }}>
                          ✓ 検証OK: {modelValid.shards}シャード / {modelValid.size_gb.toFixed(2)} GiB
                          {modelValid.has_tokenizer ? " / トークナイザーあり" : ""}
                        </span>
                      )}
                      {modelError && (
                        <span className="field-hint" style={{ color: "#991b1b", fontWeight: 600 }}>
                          ⚠ {modelError}
                        </span>
                      )}
                    </div>

                    <div className="field">
                      <label>データセット (.json / .jsonl)</label>
                      <div className="input-row">
                        <input
                          type="text"
                          className="mono-input"
                          value={datasetPath}
                          onChange={(e) => setDatasetPath(e.target.value)}
                          placeholder="C:/data/train.jsonl"
                        />
                        <button className="btn" onClick={pickDataset}>
                          <FolderOpen size={14} /> 選択
                        </button>
                      </div>
                    </div>
                  </div>
                </section>

                {/* Hyperparameters & SHFT Settings */}
                <section className="card">
                  <h2 className="card-title">
                    <span>学習・SHFT 設定</span>
                  </h2>
                  <div className="stack" style={{ gap: 14 }}>
                    <div className="form-grid-3">
                      <div className="field">
                        <label>コンテキスト長</label>
                        <input
                          type="number"
                          min={512}
                          max={262144}
                          step={512}
                          value={contextLen}
                          onChange={(e) => setContextLen(Number(e.target.value))}
                        />
                        <span className="field-hint">512 〜 262,144</span>
                      </div>
                      <div className="field">
                        <label>エポック数</label>
                        <input
                          type="number"
                          min={1}
                          max={100}
                          value={epochs}
                          onChange={(e) => setEpochs(Number(e.target.value))}
                        />
                      </div>
                      <div className="field">
                        <label>学習率</label>
                        <input
                          type="number"
                          step={0.00001}
                          min={0.000001}
                          value={lr}
                          onChange={(e) => setLr(Number(e.target.value))}
                        />
                        <span className="field-hint">デフォルト: 0.0002</span>
                      </div>
                    </div>

                    <div className="form-grid-3">
                      <div className="field">
                        <label>Prefix Freeze 層数</label>
                        <input
                          type="number"
                          min={0}
                          max={32}
                          value={prefixFreeze}
                          onChange={(e) => setPrefixFreeze(Number(e.target.value))}
                        />
                        <span className="field-hint">0 = 自動（動的決定）</span>
                      </div>
                      <div className="field">
                        <label>Top-k 保持率 (%)</label>
                        <input
                          type="number"
                          min={25}
                          max={100}
                          value={topkRatio}
                          onChange={(e) => setTopkRatio(Number(e.target.value))}
                        />
                      </div>
                      <div className="field">
                        <label>学習 / 検証件数</label>
                        <div className="input-row">
                          <input
                            type="number"
                            min={4}
                            value={trainSamples}
                            onChange={(e) => setTrainSamples(Number(e.target.value))}
                            title="学習件数"
                          />
                          <input
                            type="number"
                            min={1}
                            value={valSamples}
                            onChange={(e) => setValSamples(Number(e.target.value))}
                            title="検証件数"
                          />
                        </div>
                      </div>
                    </div>

                    <div className="form-grid-2">
                      <div className="switch-row">
                        <span>2段階 Freeze（FMR + IRM）</span>
                        <input
                          type="checkbox"
                          checked={useFmr2Stage}
                          onChange={(e) => setUseFmr2Stage(e.target.checked)}
                        />
                      </div>
                      <div className="switch-row">
                        <span>Top-k トークンスパース化</span>
                        <input
                          type="checkbox"
                          checked={useTopk}
                          onChange={(e) => setUseTopk(e.target.checked)}
                        />
                      </div>
                    </div>

                    <div className="form-grid-2">
                      <div className="field">
                        <label>マイクロバッチ</label>
                        <select value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))}>
                          <option value={1}>1</option>
                          <option value={2}>2</option>
                          <option value={4}>4</option>
                        </select>
                      </div>
                      <div className="field">
                        <label>勾配累積ステップ</label>
                        <select value={gradAccum} onChange={(e) => setGradAccum(Number(e.target.value))}>
                          <option value={1}>1</option>
                          <option value={2}>2</option>
                          <option value={4}>4</option>
                          <option value={8}>8</option>
                        </select>
                      </div>
                    </div>

                    <div className="action-bar">
                      <span className="field-hint">
                        実効バッチ: {batchSize * gradAccum} / 出力先: {projectFolder}/{projectName}
                      </span>
                      <div style={{ display: "flex", gap: 8 }}>
                        {running ? (
                          <button className="btn btn-danger" onClick={handleStop}>
                            <Square size={14} /> 停止
                          </button>
                        ) : (
                          <button
                            className="btn btn-primary"
                            onClick={handleStart}
                            disabled={preparing || Boolean(modelError)}
                          >
                            <Play size={14} /> {preparing ? "準備中…" : "チューニング開始"}
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                </section>

                {/* Overfitting alert */}
                {overfitWarning && (
                  <div className="alert alert-warn">
                    <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
                    <div>{overfitWarning}</div>
                  </div>
                )}

                {/* Progress, Gradients & ETA */}
                <section className="card">
                  <h2 className="card-title">
                    <span>学習状況・勾配・予想終了時間</span>
                    <span className="badge badge-blue">
                      {latestMetric ? `${progressPct.toFixed(1)}%` : "0.0%"}
                    </span>
                  </h2>

                  <div className="progress-track" style={{ marginBottom: 14 }}>
                    <div className="progress-fill" style={{ width: `${progressPct}%` }} />
                  </div>

                  <div className="kpi-grid-4" style={{ marginBottom: 16 }}>
                    <div className="kpi-box">
                      <div className="kpi-label">Loss</div>
                      <div className="kpi-value">{latestMetric ? latestMetric.loss.toFixed(4) : "--"}</div>
                      <div className="kpi-sub">
                        {evalBefore ? `開始前 Val: ${evalBefore.val_loss.toFixed(3)}` : "検証待機"}
                      </div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">勾配ノルム</div>
                      <div className="kpi-value">{latestMetric ? latestMetric.gnorm.toFixed(3) : "--"}</div>
                      <div className="kpi-sub">{latestMetric?.stage || "--"}</div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">スループット</div>
                      <div className="kpi-value">
                        {latestMetric ? `${latestMetric.tok_per_sec.toFixed(0)}` : "--"}
                      </div>
                      <div className="kpi-sub">tok/s</div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">予想残り時間</div>
                      <div className="kpi-value">{running ? formatDuration(etaSeconds) : "--"}</div>
                      <div className="kpi-sub">
                        {completedSteps} / {totalEstimatedSteps} ステップ
                      </div>
                    </div>
                  </div>

                  <div className="form-grid-2">
                    <div>
                      <div className="kpi-label" style={{ marginBottom: 6 }}>Loss 推移</div>
                      <SimpleLineChart
                        data={metrics.map((m) => ({ x: m.globalStep, y: m.loss }))}
                        color="#0050c9"
                        height={155}
                      />
                    </div>
                    <div>
                      <div className="kpi-label" style={{ marginBottom: 6 }}>勾配ノルム推移</div>
                      <SimpleLineChart
                        data={metrics.map((m) => ({ x: m.globalStep, y: m.gnorm }))}
                        color="#0a0b0d"
                        height={155}
                      />
                    </div>
                  </div>
                </section>

                {/* Post-training: Benchmark choice & Export */}
                {completionStage !== "idle" && (
                  <section className="card">
                    <h2 className="card-title">
                      <span className="card-title-row">
                        <CheckCircle2 size={16} color="#16a34a" />
                        <span>完了後のベンチマーク・エクスポート</span>
                      </span>
                    </h2>

                    {completionStage === "ask_bench" && (
                      <div className="stack" style={{ gap: 12 }}>
                        <p style={{ margin: 0, color: "#4b5563" }}>
                          チューニングが完了しました。モデルの能力ベンチマークを実行しますか？
                        </p>
                        <div style={{ display: "flex", gap: 10 }}>
                          <button className="btn btn-primary" onClick={handleRunBenchmark}>
                            ベンチマークを実行
                          </button>
                          <button className="btn" onClick={() => setCompletionStage("export")}>
                            スキップしてエクスポートへ
                          </button>
                        </div>
                      </div>
                    )}

                    {completionStage === "running_bench" && (
                      <div className="alert">能力ベンチマークを実行中です…</div>
                    )}

                    {completionStage === "bench_done" && (
                      <div className="stack" style={{ gap: 14 }}>
                        {benchError ? (
                          <div className="alert alert-err">{benchError}</div>
                        ) : (
                          benchResults && (
                            <>
                              <div className="kpi-grid-2">
                                {Object.entries(benchResults).map(([key, r]) => (
                                  <div key={key} className="kpi-box">
                                    <div className="kpi-label" style={{ marginBottom: 8 }}>{r.label}</div>
                                    <div className="kv-list">
                                      <div className="kv-row">
                                        <span className="kv-k">Val Loss / PPL</span>
                                        <span className="kv-v">
                                          {r.hf_val_loss.toFixed(4)} / {r.hf_val_ppl.toFixed(2)}
                                        </span>
                                      </div>
                                      {r.top1_acc_pct !== undefined && (
                                        <div className="kv-row">
                                          <span className="kv-k">次トークン Top-1 / Top-5</span>
                                          <span className="kv-v">
                                            {r.top1_acc_pct.toFixed(1)}% / {(r.top5_acc_pct ?? 0).toFixed(1)}%
                                          </span>
                                        </div>
                                      )}
                                      {r.knowledge_total !== undefined && (
                                        <div className="kv-row">
                                          <span className="kv-k">知識 QA</span>
                                          <span className="kv-v">
                                            {r.knowledge_correct}/{r.knowledge_total} ({(r.knowledge_acc_pct ?? 0).toFixed(0)}%)
                                          </span>
                                        </div>
                                      )}
                                      {r.reasoning_total !== undefined && (
                                        <div className="kv-row">
                                          <span className="kv-k">推論・数学 QA</span>
                                          <span className="kv-v">
                                            {r.reasoning_correct}/{r.reasoning_total} ({(r.reasoning_acc_pct ?? 0).toFixed(0)}%)
                                          </span>
                                        </div>
                                      )}
                                      <div className="kv-row">
                                        <span className="kv-k">総合 4択正答率</span>
                                        <span className="kv-v">
                                          {r.mc_correct}/{r.mc_total} ({r.mc_acc_pct.toFixed(1)}%)
                                        </span>
                                      </div>
                                      <div className="kv-row">
                                        <span className="kv-k">正常停止率</span>
                                        <span className="kv-v">
                                          {r.clean_stop_count}/{r.total_prompts}
                                        </span>
                                      </div>
                                    </div>
                                  </div>
                                ))}
                              </div>
                              {benchResults.trained?.generations && benchResults.trained.generations.length > 0 && (
                                <div className="stack" style={{ gap: 8 }}>
                                  <div className="kpi-label">応答生成サンプル比較</div>
                                  {benchResults.trained.generations.map((g, idx) => (
                                    <div key={idx} className="kpi-box" style={{ background: "#ffffff" }}>
                                      <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 4 }}>
                                        Q: {g.prompt}
                                      </div>
                                      {benchResults.base?.generations?.[idx] && (
                                        <div style={{ fontSize: 12, color: "#6b7280", marginBottom: 4 }}>
                                          [学習前] {benchResults.base.generations[idx].response}
                                        </div>
                                      )}
                                      <div style={{ fontSize: 12, color: "#0a0b0d" }}>
                                        [学習後] {g.response}
                                      </div>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </>
                          )
                        )}
                        <div>
                          <button className="btn btn-primary" onClick={() => setCompletionStage("export")}>
                            エクスポート形式を選択する
                          </button>
                        </div>
                      </div>
                    )}

                    {(completionStage === "export" || completionStage === "exported") && (
                      <div className="stack" style={{ gap: 14 }}>
                        <div className="quant-grid">
                          {EXPORT_FORMATS.map((f, i) => (
                            <button
                              key={`${f.id}-${f.quant}`}
                              className={`quant-card ${selectedExport === i ? "selected" : ""}`}
                              onClick={() => setSelectedExport(i)}
                            >
                              <div className="quant-name">{f.name}</div>
                              <div className="quant-desc">{f.desc}</div>
                            </button>
                          ))}
                        </div>
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
                          <span className="field-hint">
                            選択中: {EXPORT_FORMATS[selectedExport].name}
                          </span>
                          <button className="btn btn-dark" onClick={handleExport} disabled={exporting}>
                            <Download size={14} /> {exporting ? "エクスポート中…" : "エクスポートを実行"}
                          </button>
                        </div>
                        {exportError && (
                          <div className="alert alert-err" style={{ whiteSpace: "pre-wrap" }}>
                            {exportError}
                          </div>
                        )}
                        {exportResult && (
                          <div className="alert alert-ok">
                            <CheckCircle2 size={16} style={{ flexShrink: 0 }} />
                            <div>
                              {exportResult.message}（{exportResult.output_path}）
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </section>
                )}

                {/* Execution Log */}
                <section className="card">
                  <h2 className="card-title">実行ログ</h2>
                  <div className="log-box" ref={logBoxRef}>
                    {logs.length === 0 ? (
                      <div className="log-info">ログ待機中…</div>
                    ) : (
                      logs.map((l) => (
                        <div key={l.id} className={`log-line log-${l.level}`}>
                          {l.text}
                        </div>
                      ))
                    )}
                  </div>
                </section>
              </div>

              {/* Right Column: Device Recognition Card + Mini Monitor */}
              <div className="stack">
                <section className="card card-muted">
                  <h2 className="card-title">
                    <span className="card-title-row">
                      <Cpu size={15} />
                      <span>デバイス認識</span>
                    </span>
                    <button
                      className="btn"
                      style={{ height: 28, padding: "0 9px", fontSize: 11 }}
                      onClick={handleRefreshGpu}
                      disabled={probing}
                    >
                      <RefreshCw size={12} /> 更新
                    </button>
                  </h2>
                  {gpu ? (
                    <div className="kv-list">
                      <div className="kv-row">
                        <span className="kv-k">GPU</span>
                        <span className="kv-v" style={{ maxWidth: 190 }}>
                          {gpu.gpu_name}
                        </span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-k">Vulkan API</span>
                        <span className="kv-v">{gpu.api_version}</span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-k">メモリ構成</span>
                        <span className="kv-v">{gpu.is_uma ? "UMA (統合)" : "Dedicated"}</span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-k">VRAM ヒープ</span>
                        <span className="kv-v">{gpu.vram_gib} GiB</span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-k">WMMA</span>
                        <span className="kv-v">{gpu.coop_matrix.includes("SUPPORTED") ? "対応" : "非対応"}</span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-k">エンジン</span>
                        <span className="kv-v">{env?.shft_found ? "接続済み" : "未検出"}</span>
                      </div>
                    </div>
                  ) : (
                    <div className="field-hint">{probing ? "検出中…" : "GPU 未検出"}</div>
                  )}
                </section>

                {/* Mini Monitor: GPU Load & Temp */}
                <section className="card">
                  <h2 className="card-title">
                    <span className="card-title-row">
                      <Thermometer size={15} />
                      <span>簡易モニター</span>
                    </span>
                    <button
                      className="btn"
                      style={{ height: 28, padding: "0 9px", fontSize: 11 }}
                      onClick={() => setTab("monitor")}
                    >
                      詳細
                    </button>
                  </h2>
                  <div className="kpi-grid-2">
                    <div className="kpi-box">
                      <div className="kpi-label">GPU 使用率</div>
                      <div className="kpi-value">
                        {telemetry ? `${telemetry.gpu_load_pct.toFixed(0)}%` : "--"}
                      </div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">温度</div>
                      <div className="kpi-value">
                        {telemetry?.gpu_temp_c != null ? `${telemetry.gpu_temp_c.toFixed(0)}°C` : "N/A"}
                      </div>
                    </div>
                  </div>
                  <div style={{ marginTop: 12 }}>
                    <SimpleLineChart
                      data={telHistory.map((p) => ({ x: p.idx, y: p.gpu_load_pct }))}
                      minY={0}
                      maxY={100}
                      unit="%"
                      color="#0050c9"
                      height={110}
                    />
                  </div>
                </section>
              </div>
            </div>
          </>
        ) : (
          /* Monitor Tab */
          <>
            <header className="page-header">
              <div>
                <h1 className="page-title">モニター</h1>
                <p className="page-subtitle">GPU / CPU 負荷・温度・メモリ使用量のリアルタイム監視</p>
              </div>
              <span className="badge badge-ok">3.5秒間隔で更新</span>
            </header>

            <div className="stack">
              <div className="kpi-grid-4">
                <div className="kpi-box">
                  <div className="kpi-label">GPU 使用率</div>
                  <div className="kpi-value">
                    {telemetry ? `${telemetry.gpu_load_pct.toFixed(1)}%` : "--"}
                  </div>
                  <div className="kpi-sub">{gpu?.gpu_name || "GPU"}</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">CPU 使用率</div>
                  <div className="kpi-value">
                    {telemetry ? `${telemetry.cpu_load_pct.toFixed(1)}%` : "--"}
                  </div>
                  <div className="kpi-sub">Total</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">温度</div>
                  <div className="kpi-value">
                    {telemetry?.gpu_temp_c != null ? `${telemetry.gpu_temp_c.toFixed(1)}°C` : "N/A"}
                  </div>
                  <div className="kpi-sub">センサー取得値</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">VRAM 使用量</div>
                  <div className="kpi-value">
                    {telemetry ? `${telemetry.vram_used_gib.toFixed(2)} GiB` : "--"}
                  </div>
                  <div className="kpi-sub">
                    Shared: {telemetry ? `${telemetry.vram_shared_gib.toFixed(2)} GiB` : "--"}
                  </div>
                </div>
              </div>

              <div className="form-grid-2">
                <section className="card">
                  <h2 className="card-title">GPU / CPU 負荷推移 (%)</h2>
                  <SimpleLineChart
                    data={telHistory.map((p) => ({ x: p.idx, y: p.gpu_load_pct }))}
                    secondary={telHistory.map((p) => ({ x: p.idx, y: p.cpu_load_pct }))}
                    color="#0050c9"
                    secondaryColor="#0a0b0d"
                    label="GPU %"
                    secondaryLabel="CPU %"
                    minY={0}
                    maxY={100}
                    unit="%"
                    height={200}
                  />
                </section>

                <section className="card">
                  <h2 className="card-title">温度推移 (°C)</h2>
                  <SimpleLineChart
                    data={telHistory
                      .filter((p) => p.gpu_temp_c != null)
                      .map((p) => ({ x: p.idx, y: p.gpu_temp_c as number }))}
                    color="#0050c9"
                    label="温度 (°C)"
                    minY={20}
                    maxY={100}
                    unit="°C"
                    height={200}
                  />
                </section>
              </div>

              <section className="card">
                <h2 className="card-title">VRAM / RAM 使用量推移 (GiB)</h2>
                <SimpleLineChart
                  data={telHistory.map((p) => ({ x: p.idx, y: p.vram_used_gib }))}
                  secondary={telHistory.map((p) => ({ x: p.idx, y: p.ram_used_gib }))}
                  color="#0050c9"
                  secondaryColor="#0a0b0d"
                  label="VRAM (GiB)"
                  secondaryLabel={`RAM (GiB / ${telemetry ? telemetry.ram_total_gib.toFixed(1) : "--"})`}
                  minY={0}
                  unit="G"
                  height={210}
                />
              </section>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
