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
import { getFeatureFriendlyName } from "../utils/plainEnglish";

interface FeatureContributionChartProps {
  title: string;
  items: FeatureContributionItem[];
  scaleLabel?: string | null;
}

export function FeatureContributionChart({
  title,
  items,
}: FeatureContributionChartProps) {
  const chartData = items.slice(0, 10).map((item) => ({
    feature: getFeatureFriendlyName(item.feature),
    contribution: Number(item.contribution.toFixed(4)),
    rawValue: item.raw_value,
    unit: item.unit,
  }));

  return (
    <div className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
      <div>
        <h3 className="text-sm font-semibold text-navy">{title}</h3>
        <p className="mt-1 text-xs text-slateMuted">
          Bars pointing right (amber-ochre) increased the model&apos;s predicted score; bars pointing
          left (teal) decreased it. These patterns reflect statistical model behaviour rather than
          medical cause.
        </p>
      </div>

      <div className="mt-4 h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} layout="vertical" margin={{ top: 5, right: 24, left: 20, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E7E5E4" />
            <XAxis type="number" tick={{ fontSize: 11, fill: "#52525B" }} />
            <YAxis
              type="category"
              dataKey="feature"
              width={175}
              tick={{ fontSize: 11, fill: "#0F172A" }}
            />
            <Tooltip
              formatter={(value: number) => [
                value >= 0 ? `+${value.toFixed(4)} (increased score)` : `${value.toFixed(4)} (decreased score)`,
                "Impact",
              ]}
            />
            <ReferenceLine x={0} stroke="#0F172A" strokeWidth={1} />
            <Bar dataKey="contribution" radius={[0, 4, 4, 0]}>
              {chartData.map((entry) => (
                <Cell
                  key={entry.feature}
                  fill={entry.contribution >= 0 ? "#B45309" : "#0D6E6E"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
