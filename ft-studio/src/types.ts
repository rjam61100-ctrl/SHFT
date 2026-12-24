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

export interface FmrLayerState {
  layer: number;
  state: "FROZEN" | "PARTIAL" | "ACTIVE" | "IDLE";
  rank: number;
}

export interface ProfileMetrics {
  lin_fwd_ms: number;
  lin_bwd_ms: number;
  mlp_gemm_ms: number;
  mlp_tflops: number;
  delta_fwd_ms: number;
  delta_bwd_ms: number;
  lora_bwd_ms: number;
  full_fwd_ms: number;
  full_bwd_ms: number;
  gqa_fwd_ms: number;
  gqa_bwd_ms: number;
  lm_head_ms: number;
  est_s1_ms: number;
  est_s1_tps: number;
  est_s2_ms: number;
  est_s2_tps: number;
  vram_gib: number;
}

export interface LoraExportInfo {
  name: string;
  dir: string;
  has_log: boolean;
  log_path: string;
  weights_mb: number;
  active_layers: number;
  frozen_layers: number;
  lora_alpha: number;
  lora_r_max: number;
}

export interface CsvMetricRow {
  epoch: number;
  step: number;
  loss: number;
  grad_norm: number;
  step_sec: number;
  tok_per_sec: number;
  vram_mib: number;
  stage: string;
}
