import type { ConfusionMatrixData } from "../types/api";

export function ConfusionMatrix({
  matrix,
  title,
}: {
  matrix: ConfusionMatrixData;
  title: string;
}) {
  const total = matrix.tn + matrix.fp + matrix.fn + matrix.tp;
  return (
    <div className="rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <h4 className="text-xs font-semibold uppercase tracking-wide text-navy">{title}</h4>
        <span className="font-mono text-[11px] text-slateMuted">n = {total}</span>
      </div>
      <div className="mt-3 grid grid-cols-3 gap-1.5 text-center text-xs">
        <div />
        <div className="py-1 font-medium text-slateMuted">Pred 0</div>
        <div className="py-1 font-medium text-slateMuted">Pred 1</div>

        <div className="flex items-center justify-end pr-2 font-medium text-slateMuted">Actual 0</div>
        <div className="rounded border border-tealAccent/30 bg-softTeal/60 p-2.5">
          <div className="font-mono text-sm font-semibold text-navy">{matrix.tn}</div>
          <div className="text-[10px] text-slateMuted">True Neg</div>
        </div>
        <div className="rounded border border-warnAmber/30 bg-amber-50 p-2.5">
          <div className="font-mono text-sm font-semibold text-warnAmber">{matrix.fp}</div>
          <div className="text-[10px] text-slateMuted">False Pos</div>
        </div>

        <div className="flex items-center justify-end pr-2 font-medium text-slateMuted">Actual 1</div>
        <div className="rounded border border-criticalRed/30 bg-red-50 p-2.5">
          <div className="font-mono text-sm font-semibold text-criticalRed">{matrix.fn}</div>
          <div className="text-[10px] text-slateMuted">False Neg</div>
        </div>
        <div className="rounded border border-tealAccent/30 bg-softTeal/60 p-2.5">
          <div className="font-mono text-sm font-semibold text-tealAccent">{matrix.tp}</div>
          <div className="text-[10px] text-slateMuted">True Pos</div>
        </div>
      </div>
    </div>
  );
}
