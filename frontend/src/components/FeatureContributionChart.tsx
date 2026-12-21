import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FeatureContributionItem } from "../types/api";

interface FeatureContributionChartProps {
  title: string;
  items: FeatureContributionItem[];
  scaleLabel?: string | null;
}

export function FeatureContributionChart({
  title,
  items,
  scaleLabel,
}: FeatureContributionChartProps) {
  const chartData = items.slice(0, 12).map((item) => ({
    feature: item.feature,
    contribution: Number(item.contribution.toFixed(4)),
    rawValue: item.raw_value,
    unit: item.unit,
  }));

  return (
    <div className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-navy">{title}</h3>
          <p className="text-xs text-slateMuted">
            Scale: <span className="font-mono">{scaleLabel ?? "model_output"}</span> · Red shifts
            toward positive class 1; Teal shifts toward negative class 0. Statistical model
            reliance only (NOT causal).
          </p>
        </div>
      </div>

      <div className="mt-4 h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} layout="vertical" margin={{ top: 5, right: 24, left: 24, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis type="number" tick={{ fontSize: 11, fill: "#64748B" }} />
            <YAxis
              type="category"
              dataKey="feature"
              width={130}
              tick={{ fontSize: 11, fill: "#1E293B" }}
            />
            <Tooltip
              formatter={(value: number) => [value.toFixed(4), `SHAP (${scaleLabel ?? "score"})`]}
            />
            <ReferenceLine x={0} stroke="#1E293B" strokeWidth={1} />
            <Bar dataKey="contribution" radius={[0, 3, 3, 0]}>
              {chartData.map((entry) => (
                <Cell
                  key={entry.feature}
                  fill={entry.contribution >= 0 ? "#DC2626" : "#0F766E"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
