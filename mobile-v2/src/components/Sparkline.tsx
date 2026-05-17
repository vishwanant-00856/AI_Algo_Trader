/**
 * Sparkline — tiny line chart for the Today screen's P&L curve.
 *
 * Uses react-native-svg directly (no axes, no labels, just a line).
 * Color matches data direction: green if last >= first, red otherwise.
 */
import React from "react";
import { View } from "react-native";
import Svg, { Polyline, Polygon } from "react-native-svg";
import { useTheme } from "../theme/useTheme";

interface SparklineProps {
  data: number[];
  width?: number;
  height?: number;
}

export function Sparkline({ data, width = 280, height = 48 }: SparklineProps) {
  const theme = useTheme();
  if (!data || data.length < 2) {
    return <View style={{ width, height }} />;
  }

  const min = Math.min(...data);
  const max = Math.max(...data);
  const range = max - min || 1;

  const points = data
    .map((v, i) => {
      const x = (i / (data.length - 1)) * width;
      const y = height - ((v - min) / range) * height;
      return `${x},${y}`;
    })
    .join(" ");

  const filledPolygon = `0,${height} ${points} ${width},${height}`;

  const trendUp = data[data.length - 1] >= data[0];
  const lineColor = trendUp ? theme.colors.green : theme.colors.red;
  const fillColor = trendUp ? theme.colors.greenSoft : theme.colors.redSoft;

  return (
    <View style={{ width, height }}>
      <Svg width={width} height={height}>
        <Polygon points={filledPolygon} fill={fillColor} />
        <Polyline
          points={points}
          fill="none"
          stroke={lineColor}
          strokeWidth={2}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
      </Svg>
    </View>
  );
}
