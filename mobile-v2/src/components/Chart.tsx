/**
 * Chart — pure react-native-svg line/area chart.
 *
 * Originally used victory-native, but `victory-native@41.20` pulls
 * `@shopify/react-native-skia@2.x` which requires React 19 — Expo SDK 51
 * is on React 18, dependency tree won't resolve. Replaced with a
 * dependency-free SVG implementation that does what we actually need:
 *
 *   - 1-N line / area series
 *   - Y-axis tick labels (4 ticks, formatted with the optional `formatY`)
 *   - Horizontal grid lines aligned to the ticks
 *   - Range pills row (1W / 1M / All) — pure UI, caller does the slicing
 *
 * Theme-aware via useTheme(). No external chart lib.
 */
import React, { useMemo, useState } from "react";
import { View, Text, Pressable } from "react-native";
import Svg, { G, Line, Polyline, Polygon, Text as SvgText } from "react-native-svg";
import { useTheme } from "../theme/useTheme";

export type ChartPoint = { x: number; y: number };
export type ChartSeries = {
  data: ChartPoint[];
  color: string;
  area?: boolean;
  fillOpacity?: number;
};

interface ChartProps {
  series: ChartSeries[];
  height?: number;
  width?: number;            // optional — defaults to parent flex; pass for exact sizing
  rangePills?: string[];
  defaultRange?: string;
  onRangeChange?: (range: string) => void;
  formatY?: (v: number) => string;
}

const DEFAULT_W = 320;
const PAD_LEFT = 48;
const PAD_RIGHT = 12;
const PAD_TOP = 8;
const PAD_BOTTOM = 22;

function defaultFormatY(v: number): string {
  if (Math.abs(v) >= 100000) return `${(v / 1000).toFixed(0)}k`;
  if (Math.abs(v) >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return v.toFixed(0);
}

export function Chart({
  series,
  height = 240,
  width,
  rangePills,
  defaultRange,
  onRangeChange,
  formatY = defaultFormatY,
}: ChartProps) {
  const theme = useTheme();
  const [activeRange, setActiveRange] = useState(
    defaultRange ?? rangePills?.[rangePills.length - 1] ?? "All"
  );

  const w = width ?? DEFAULT_W;
  const plotW = w - PAD_LEFT - PAD_RIGHT;
  const plotH = height - PAD_TOP - PAD_BOTTOM;

  const { yMin, yMax, xMin, xMax } = useMemo(() => {
    let lo = Infinity, hi = -Infinity, xlo = Infinity, xhi = -Infinity;
    for (const s of series) {
      for (const p of s.data) {
        if (p.y < lo) lo = p.y;
        if (p.y > hi) hi = p.y;
        if (p.x < xlo) xlo = p.x;
        if (p.x > xhi) xhi = p.x;
      }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { yMin: 0, yMax: 1, xMin: 0, xMax: 1 };
    const yPad = Math.max((hi - lo) * 0.06, 0.5);
    return { yMin: lo - yPad, yMax: hi + yPad, xMin: xlo, xMax: xhi };
  }, [series]);

  const xRange = xMax - xMin || 1;
  const yRange = yMax - yMin || 1;

  const mapX = (x: number) => PAD_LEFT + ((x - xMin) / xRange) * plotW;
  const mapY = (y: number) => PAD_TOP + (1 - (y - yMin) / yRange) * plotH;

  // 4 evenly-spaced y-ticks
  const ticks = useMemo(() => {
    const out: { y: number; px: number; label: string }[] = [];
    for (let i = 0; i < 4; i++) {
      const yVal = yMin + (yRange * i) / 3;
      out.push({ y: yVal, px: mapY(yVal), label: formatY(yVal) });
    }
    return out.reverse();   // top-to-bottom
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [yMin, yMax, plotH, formatY]);

  const handleRange = (r: string) => {
    setActiveRange(r);
    onRangeChange?.(r);
  };

  return (
    <View style={{ width: w }}>
      {rangePills && rangePills.length > 0 && (
        <View style={{ flexDirection: "row", gap: theme.spacing.xs, marginBottom: theme.spacing.sm }}>
          {rangePills.map((r) => (
            <Pressable
              key={r}
              onPress={() => handleRange(r)}
              style={{
                paddingHorizontal: theme.spacing.md,
                paddingVertical: 6,
                borderRadius: theme.radius.pill,
                backgroundColor: activeRange === r ? theme.colors.primary : theme.colors.surfaceAlt,
              }}
            >
              <Text
                style={{
                  fontSize: 12,
                  fontWeight: "700",
                  letterSpacing: 0.4,
                  color: activeRange === r ? "#fff" : theme.colors.textDim,
                }}
              >
                {r}
              </Text>
            </Pressable>
          ))}
        </View>
      )}

      <Svg width={w} height={height}>
        {/* gridlines + y-axis tick labels */}
        <G>
          {ticks.map((t, i) => (
            <G key={i}>
              <Line
                x1={PAD_LEFT}
                x2={w - PAD_RIGHT}
                y1={t.px}
                y2={t.px}
                stroke={theme.colors.border}
                strokeWidth={1}
                strokeDasharray="3,5"
              />
              <SvgText
                x={PAD_LEFT - 6}
                y={t.px + 3}
                fontSize={10}
                fill={theme.colors.textDim}
                textAnchor="end"
              >
                {t.label}
              </SvgText>
            </G>
          ))}
        </G>

        {/* baseline x-axis */}
        <Line
          x1={PAD_LEFT}
          x2={w - PAD_RIGHT}
          y1={PAD_TOP + plotH}
          y2={PAD_TOP + plotH}
          stroke={theme.colors.border}
          strokeWidth={1}
        />

        {/* series */}
        {series.map((s, idx) => {
          if (s.data.length === 0) return null;
          const points = s.data.map((p) => `${mapX(p.x)},${mapY(p.y)}`).join(" ");
          if (s.area) {
            // Polygon: line + drop to baseline at both ends
            const xFirst = mapX(s.data[0].x);
            const xLast = mapX(s.data[s.data.length - 1].x);
            const yBase = PAD_TOP + plotH;
            const polygonPts = `${xFirst},${yBase} ${points} ${xLast},${yBase}`;
            return (
              <G key={idx}>
                <Polygon
                  points={polygonPts}
                  fill={s.color}
                  fillOpacity={s.fillOpacity ?? 0.15}
                />
                <Polyline
                  points={points}
                  stroke={s.color}
                  strokeWidth={2}
                  fill="none"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              </G>
            );
          }
          return (
            <Polyline
              key={idx}
              points={points}
              stroke={s.color}
              strokeWidth={2}
              fill="none"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          );
        })}
      </Svg>
    </View>
  );
}
