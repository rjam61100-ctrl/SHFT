export interface EnvInfo {
  repo_root: string;
  shft_bin: string;
  shft_found: boolean;
  default_model_dir: string;
  default_data_dir: string;
  default_out_dir: string;
}

export interface GpuInfo {
  gpu_name: string;
  api_version: string;
  is_uma: boolean;
  vram_gib: number;
  subgroup_size: string;
  coop_matrix: string;
  queues: string;
  raw_output: string;
}

export interface TrainConfig {
  shft_bin: string;
  model_dir: string;
  data_dir: string;
  out_dir: string;
  seq_len: number;
  batch_size: number;
  grad_accum: number;
  epochs: number;
  train_samples: number;
  val_samples: number;
  lr: number;
  prefix_freeze: number;
  topk_capacity: number;
  use_fmr_2stage: boolean;
  use_topk: boolean;
  validate: boolean;
}

export interface LogEntry {
  id: number;
  level: "info" | "warn" | "err" | "success";
  text: string;
}

export interface MetricPoint {
  globalStep: number;
  epoch: number;
  step: number;
  total_steps: number;
  stage: string;
  loss: number;
  gnorm: number;
  step_sec: number;
  tok_per_sec: number;
  vram_mib: number;
  nan_skip: boolean;
}

export interface EpochSummary {
  epoch: number;
  avg_train_loss: number;
  val_loss: number;
  val_ppl: number;
  throughput: number;
  total_sec: number;
}

export interface SystemTelemetry {
  gpu_load_pct: number;
  cpu_load_pct: number;
  gpu_temp_c: number | null;
  vram_used_gib: number;
  vram_shared_gib: number;
  ram_used_gib: number;
  ram_total_gib: number;
}

export interface TelemetryPoint extends SystemTelemetry {
  idx: number;
  label: string;
}

export interface ExportResult {
  ok: boolean;
  format: string;
  output_path: string;
  message: string;
}

export interface LocalModelInfo {
  name: string;
  path: string;
  shards: number;
  size_gb: number;
  has_tokenizer: boolean;
  complete: boolean;
  missing_shards: string[];
}

export interface BenchmarkGeneration {
  prompt: string;
  response: string;
  tokens: number;
  stopped_clean: boolean;
}

export interface BenchmarkModelSummary {
  label: string;
  merged_adapters?: number;
  hf_val_loss: number;
  hf_val_ppl: number;
  val_tokens?: number;
  top1_acc_pct?: number;
  top5_acc_pct?: number;
  knowledge_correct?: number;
  knowledge_total?: number;
  knowledge_acc_pct?: number;
  reasoning_correct?: number;
  reasoning_total?: number;
  reasoning_acc_pct?: number;
  mc_correct: number;
  mc_total: number;
  mc_acc_pct: number;
  clean_stop_count: number;
  total_prompts: number;
  avg_gen_tokens: number;
  generations?: BenchmarkGeneration[];
}
