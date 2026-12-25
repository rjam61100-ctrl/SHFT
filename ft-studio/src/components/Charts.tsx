import React from "react";

interface LineChartProps {
  data: { x: number; y: number }[];
  secondary?: { x: number; y: number }[];
  color?: string;
  secondaryColor?: string;
  unit?: string;
  height?: number;
  minY?: number;
  maxY?: number;
  label?: string;
  secondaryLabel?: string;
}

export const SimpleLineChart: React.FC<LineChartProps> = ({
  data,
  secondary,
  color = "#0050c9",
  secondaryColor = "#0a0b0d",
  unit = "",
  height = 170,
  minY,
  maxY,
  label,
  secondaryLabel,
}) => {
  if (data.length === 0) {
    return <div className="chart-empty">データがまだありません</div>;
  }

  const width = 620;
  const padL = 48;
  const padR = 14;
  const padT = 14;
  const padB = 26;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const allY = [...data.map((d) => d.y), ...(secondary ? secondary.map((d) => d.y) : [])];
  const y0 = minY !== undefined ? minY : Math.min(...allY) * 0.95;
  const y1Raw = maxY !== undefined ? maxY : Math.max(...allY) * 1.05;
  const y1 = y1Raw <= y0 ? y0 + 1 : y1Raw;

  const x0 = data[0].x;
  const x1 = data.length > 1 ? data[data.length - 1].x : x0 + 1;

  const sx = (x: number) => padL + ((x - x0) / Math.max(1e-6, x1 - x0)) * innerW;
  const sy = (y: number) => padT + innerH - ((y - y0) / Math.max(1e-6, y1 - y0)) * innerH;

  const toPath = (pts: { x: number; y: number }[]) =>
    pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(" ");

  const ticks = 4;
  const yTicks = Array.from({ length: ticks + 1 }, (_, i) => y0 + ((y1 - y0) * i) / ticks);

  return (
    <div className="chart-wrap">
      {(label || secondaryLabel) && (
        <div style={{ display: "flex", gap: 14, fontSize: 11, color: "#4b5563", marginBottom: 6 }}>
          {label && (
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span style={{ width: 10, height: 2.5, background: color, display: "inline-block" }} />
              {label}
            </span>
          )}
          {secondaryLabel && (
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span style={{ width: 10, height: 2.5, background: secondaryColor, display: "inline-block" }} />
              {secondaryLabel}
            </span>
          )}
        </div>
      )}
      <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height} style={{ display: "block" }}>
        {yTicks.map((tv, i) => {
          const py = sy(tv);
          return (
            <g key={i}>
              <line x1={padL} y1={py} x2={width - padR} y2={py} stroke="#e5e7eb" strokeWidth="1" />
              <text x={padL - 8} y={py + 4} textAnchor="end" fontSize="10" fill="#6b7280">
                {tv >= 100 ? tv.toFixed(0) : tv.toFixed(tv >= 10 ? 1 : 2)}
                {unit}
              </text>
            </g>
          );
        })}
        <path d={toPath(data)} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" />
        {secondary && secondary.length > 0 && (
          <path
            d={toPath(secondary)}
            fill="none"
            stroke={secondaryColor}
            strokeWidth="1.8"
            strokeDasharray="4 3"
            strokeLinejoin="round"
          />
        )}
        {data.length > 0 && (
          <circle
            cx={sx(data[data.length - 1].x)}
            cy={sy(data[data.length - 1].y)}
            r="3.2"
            fill={color}
          />
        )}
      </svg>
    </div>
  );
};
