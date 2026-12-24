import React from "react";
import { FmrLayerState, MetricPoint } from "../types";

interface LineChartProps {
  title: string;
  data: MetricPoint[];
  valueKey: "loss" | "tok_per_sec" | "gnorm";
  color: string;
  unit?: string;
  referenceLine?: { value: number; label: string; color: string };
}

export const MetricChart: React.FC<LineChartProps> = ({
  title,
  data,
  valueKey,
  color,
  unit = "",
  referenceLine,
}) => {
  const W = 440;
  const H = 148;
  const padL = 44;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const vals = data.map((d) => d[valueKey]);
  const latest = vals.length > 0 ? vals[vals.length - 1] : null;
  const minRaw = vals.length > 0 ? Math.min(...vals) : 0;
  const maxRaw = vals.length > 0 ? Math.max(...vals) : 1;
  const refMax = referenceLine ? referenceLine.value : maxRaw;

  const yMin = valueKey === "tok_per_sec" ? 0 : Math.max(0, minRaw * 0.92);
  const yMax = Math.max(maxRaw, refMax) * 1.08 + 1e-4;

  const toX = (i: number) =>
    data.length <= 1 ? padL : padL + (i / (data.length - 1)) * plotW;
  const toY = (v: number) =>
    padT + plotH - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

  const points = data.map((d, i) => `${toX(i).toFixed(1)},${toY(d[valueKey]).toFixed(1)}`).join(" ");
  const areaPoints =
    data.length > 1
      ? `${toX(0).toFixed(1)},${(padT + plotH).toFixed(1)} ${points} ${toX(data.length - 1).toFixed(1)},${(padT + plotH).toFixed(1)}`
      : "";

  // Find Stage 2 transition index
  const s2Idx = data.findIndex((d) => d.stage.includes("Stage2"));

  const ticks = [0, 0.5, 1].map((t) => yMin + t * (yMax - yMin));
  const gradId = `grad-${valueKey}`;

  return (
    <div className="chart-box">
      <div className="chart-header">
        <span>{title}</span>
        <strong>
          {latest !== null
            ? `${valueKey === "tok_per_sec" ? latest.toFixed(1) : latest.toFixed(4)}${unit}`
            : "—"}
        </strong>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height="148" style={{ display: "block" }}>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.28" />
            <stop offset="100%" stopColor={color} stopOpacity="0.01" />
          </linearGradient>
        </defs>

        {/* Stage 2 shaded zone */}
        {s2Idx >= 0 && data.length > 1 && (
          <rect
            x={toX(s2Idx)}
            y={padT}
            width={Math.max(0, padL + plotW - toX(s2Idx))}
            height={plotH}
            fill="rgba(16, 185, 129, 0.06)"
          />
        )}

        {/* Horizontal grid */}
        {ticks.map((tv, idx) => (
          <g key={idx}>
            <line
              x1={padL}
              y1={toY(tv)}
              x2={padL + plotW}
              y2={toY(tv)}
              stroke="#1e2636"
              strokeWidth="1"
            />
            <text
              x={padL - 6}
              y={toY(tv) + 3}
              textAnchor="end"
              fill="#64748b"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {valueKey === "tok_per_sec" ? Math.round(tv) : tv.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Reference line (e.g. 20x target) */}
        {referenceLine && referenceLine.value <= yMax && (
          <g>
            <line
              x1={padL}
              y1={toY(referenceLine.value)}
              x2={padL + plotW}
              y2={toY(referenceLine.value)}
              stroke={referenceLine.color}
              strokeWidth="1"
              strokeDasharray="4 4"
            />
            <text
              x={padL + plotW - 4}
              y={toY(referenceLine.value) - 4}
              textAnchor="end"
              fill={referenceLine.color}
              fontSize="9"
              fontFamily="JetBrains Mono, monospace"
            >
              {referenceLine.label}
            </text>
          </g>
        )}

        {/* Stage 2 marker */}
        {s2Idx >= 0 && data.length > 1 && (
          <g>
            <line
              x1={toX(s2Idx)}
              y1={padT}
              x2={toX(s2Idx)}
              y2={padT + plotH}
              stroke="#10b981"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            <text
              x={toX(s2Idx) + 4}
              y={padT + 10}
              fill="#34d399"
              fontSize="9"
              fontFamily="JetBrains Mono, monospace"
            >
              Stage 2 IRM
            </text>
          </g>
        )}

        {data.length > 1 && <polygon points={areaPoints} fill={`url(#${gradId})`} />}
        {data.length > 1 && (
          <polyline
            fill="none"
            stroke={color}
            strokeWidth="2"
            strokeLinejoin="round"
            strokeLinecap="round"
            points={points}
          />
        )}
        {data.length === 1 && (
          <circle cx={toX(0)} cy={toY(data[0][valueKey])} r="3.5" fill={color} />
        )}
        {data.length === 0 && (
          <text
            x={padL + plotW / 2}
            y={padT + plotH / 2}
            textAnchor="middle"
            fill="#475569"
            fontSize="11"
            fontFamily="JetBrains Mono, monospace"
          >
            Awaiting telemetry...
          </text>
        )}

        {/* X axis label */}
        {data.length > 0 && (
          <>
            <text
              x={padL}
              y={H - 5}
              fill="#64748b"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              Step 1
            </text>
            <text
              x={padL + plotW}
              y={H - 5}
              textAnchor="end"
              fill="#64748b"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              Step {data.length}
            </text>
          </>
        )}
      </svg>
    </div>
  );
};

interface LayerMapProps {
  layers: FmrLayerState[];
  previewPrefixFreeze: number;
  useFmr: boolean;
  isLiveLocked: boolean;
}

export const LayerHeatmap: React.FC<LayerMapProps> = ({
  layers,
  previewPrefixFreeze,
  useFmr,
  isLiveLocked,
}) => {
  return (
    <div>
      <div className="layer-grid">
        {Array.from({ length: 32 }, (_, l) => {
          const isFullAttn = l % 4 === 3;
          const live = layers.find((x) => x.layer === l);
          let cls = "active";
          let rankLabel = "r16";

          if (isLiveLocked && live) {
            if (live.state === "FROZEN") {
              cls = "frozen";
              rankLabel = "skip";
            } else if (live.state === "PARTIAL") {
              cls = "partial";
              rankLabel = `r${live.rank}`;
            } else {
              cls = "active";
              rankLabel = `r${live.rank}`;
            }
          } else if (useFmr && l < previewPrefixFreeze) {
            cls = "frozen";
            rankLabel = "S2:0";
          }

          return (
            <div
              key={l}
              className={`layer-cell ${cls}`}
              title={`Layer ${l} (${isFullAttn ? "Full GQA Attention" : "Gated DeltaNet"}) — ${cls.toUpperCase()} (${rankLabel})`}
            >
              <span>L{l}</span>
              <span className="l-type">{isFullAttn ? "GQA" : "ΔNet"}</span>
              <span className="l-type">{rankLabel}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
