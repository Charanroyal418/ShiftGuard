interface MissingDataAnalysisProps {
  totalExpected: number;
  missingFeatures: string[];
  featureLabels?: Record<string, string>;
  maxMissingFraction?: number;
  compact?: boolean;
  showThresholdNotice?: boolean;
}

export function MissingDataAnalysis({
  totalExpected,
  missingFeatures,
  featureLabels = {},
  maxMissingFraction = 0.35,
  compact = false,
  showThresholdNotice = true,
}: MissingDataAnalysisProps) {
  const missingCount = missingFeatures.length;
  const availableCount = Math.max(0, totalExpected - missingCount);
  const missingPct = totalExpected > 0 ? (missingCount / totalExpected) * 100 : 0;
  const completenessPct = Math.max(0, Math.min(100, 100 - missingPct));
  const maxPct = Math.round(maxMissingFraction * 100);
  const exceedsLimit = totalExpected > 0 && missingCount / totalExpected > maxMissingFraction;

  return (
    <div
      className={`rounded-xl border px-4 py-3.5 ${
        exceedsLimit && showThresholdNotice
          ? "border-amber-200 bg-warmSand/80"
          : "border-borderSubtle bg-surface"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-semibold text-navy">Check Your Information</span>
        <span className="font-medium tabular-nums text-slateMuted">
          {availableCount} of {totalExpected} completed ({missingPct.toFixed(0)}% missing)
        </span>
      </div>

      <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-zinc-200">
        <div
          className={`h-full transition-all ${
            exceedsLimit && showThresholdNotice ? "bg-warnAmber" : "bg-tealAccent"
          }`}
          style={{ width: `${completenessPct}%` }}
        />
      </div>

      {exceedsLimit && showThresholdNotice && (
        <p className="mt-2.5 text-xs leading-relaxed text-warnAmber">
          More than {maxPct}% of fields are currently empty. At least {100 - maxPct}% of fields should
          be filled in for a result; otherwise ShiftGuard will explain why a result cannot be given.
        </p>
      )}

      {!compact && missingFeatures.length > 0 && (
        <div className="mt-3">
          <div className="text-[11px] font-medium text-slateMuted">
            Missing items ({missingFeatures.length}):
          </div>
          <div className="mt-1.5 flex flex-wrap gap-1.5">
            {missingFeatures.map((col) => (
              <span
                key={col}
                className="rounded-md border border-borderSubtle bg-canvas px-2 py-0.5 text-[11px] text-slateMuted"
              >
                {featureLabels[col] ?? col}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
