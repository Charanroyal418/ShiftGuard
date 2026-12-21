import type { ReliabilityEvaluateResponse } from "../types/api";
import { StatusBadge } from "./StatusBadge";
import { WarningBanner } from "./WarningBanner";

function mapCheckTone(comparison: string): string {
  const c = comparison.toUpperCase();
  if (c.includes("PASS")) return "supported";
  if (c.includes("ABSTAIN") || c.includes("FAIL")) return "error";
  if (c.includes("CAUTION")) return "warning";
  return "unavailable";
}

export function ReliabilityPanel({ data }: { data: ReliabilityEvaluateResponse }) {
  const relExp = data.reliability_explanation;
  const glossaryEntries = Object.entries(relExp?.uncertainty_and_calibration_glossary ?? {});

  return (
    <div className="space-y-4">
      <WarningBanner
        variant={
          data.prediction_status === "ACCEPTED"
            ? "info"
            : data.prediction_status === "ABSTAINED"
            ? "critical"
            : "warning"
        }
        title={`Reliability Gate Decision: ${data.prediction_status}`}
      >
        {data.abstention_reasons.length > 0
          ? `Triggered reason codes: ${data.abstention_reasons.join(", ")}`
          : "All configured validation-set uncertainty, OOD, and input completeness gates passed."}
      </WarningBanner>

      <div className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderSubtle pb-3">
          <div>
            <h3 className="text-sm font-semibold text-navy">Policy Threshold Breakdown</h3>
            <p className="font-mono text-[11px] text-slateMuted">
              policy_version: {relExp?.policy_version ?? data.policy_version ?? "unavailable"} · input_quality:{" "}
              {data.input_quality_status ?? "unknown"}
            </p>
          </div>
          <StatusBadge status={data.prediction_status} />
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-borderSubtle bg-canvas text-[11px] uppercase text-slateMuted">
              <tr>
                <th className="px-3 py-2">Check</th>
                <th className="px-3 py-2">Measured</th>
                <th className="px-3 py-2">Backend Threshold</th>
                <th className="px-3 py-2">Outcome</th>
                <th className="px-3 py-2">Explanation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-borderSubtle">
              {(relExp?.details ?? []).map((item, idx) => (
                <tr key={`${item.reason_code}-${idx}`}>
                  <td className="px-3 py-2.5 font-mono font-medium text-navy">{item.reason_code}</td>
                  <td className="px-3 py-2.5 font-mono text-navy">
                    {item.measured_score !== null && item.measured_score !== undefined
                      ? String(item.measured_score)
                      : "N/A"}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-slateMuted">
                    {item.threshold !== null && item.threshold !== undefined ? String(item.threshold) : "N/A"}
                  </td>
                  <td className="px-3 py-2.5">
                    <StatusBadge status={mapCheckTone(item.comparison)} label={item.comparison} />
                  </td>
                  <td className="px-3 py-2.5 text-slateMuted">{item.explanation}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {glossaryEntries.length > 0 && (
        <div className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-navy">Metric Definitions &amp; Limitations</h3>
          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
            {glossaryEntries.map(([key, g]) => (
              <div key={key} className="rounded border border-borderSubtle bg-canvas p-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-mono font-semibold text-navy">{key}</span>
                  <StatusBadge
                    status={g.available ? "ready" : "unavailable"}
                    label={g.available ? String(g.value) : "Not computed"}
                  />
                </div>
                <p className="mt-1 text-slateMuted">{g.definition}</p>
                <p className="mt-1 text-[11px] text-warnAmber">Limitation: {g.limitations}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
