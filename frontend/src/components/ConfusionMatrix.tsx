import type { ConfusionMatrixData } from "../types/api";

interface ConfusionMatrixProps {
  matrix: ConfusionMatrixData;
  title?: string;
}

export function ConfusionMatrix({ matrix, title = "Confusion Matrix" }: ConfusionMatrixProps) {
  const cells = [
    {
      label: "True Negative",
      code: "TN",
      val: matrix.tn,
      cls: "bg-softTeal text-navy border-tealAccent/20",
    },
    {
      label: "False Positive",
      code: "FP",
      val: matrix.fp,
      cls: "bg-warmSand text-navy border-amber-200/80",
    },
    {
      label: "False Negative",
      code: "FN",
      val: matrix.fn,
      cls: "bg-warmSand text-navy border-amber-200/80",
    },
    {
      label: "True Positive",
      code: "TP",
      val: matrix.tp,
      cls: "bg-softTeal text-navy border-tealAccent/20",
    },
  ];

  return (
    <div className="rounded-xl border border-borderSubtle bg-canvas/50 p-5">
      <h4 className="text-xs font-semibold text-navy">{title}</h4>
      <div className="mt-4 grid grid-cols-3 gap-2 text-center text-xs">
        <div />
        <div className="py-1 text-[11px] font-medium text-slateMuted">Predicted Negative</div>
        <div className="py-1 text-[11px] font-medium text-slateMuted">Predicted Positive</div>

        <div className="flex items-center justify-end pr-2 text-[11px] font-medium text-slateMuted">
          Actual Negative
        </div>
        <div className={`rounded-lg border p-3 ${cells[0].cls}`}>
          <div className="font-display text-lg font-semibold tabular-nums">{cells[0].val}</div>
          <div className="text-[11px] text-slateMuted">
            {cells[0].label} ({cells[0].code})
          </div>
        </div>
        <div className={`rounded-lg border p-3 ${cells[1].cls}`}>
          <div className="font-display text-lg font-semibold tabular-nums">{cells[1].val}</div>
          <div className="text-[11px] text-slateMuted">
            {cells[1].label} ({cells[1].code})
          </div>
        </div>

        <div className="flex items-center justify-end pr-2 text-[11px] font-medium text-slateMuted">
          Actual Positive
        </div>
        <div className={`rounded-lg border p-3 ${cells[2].cls}`}>
          <div className="font-display text-lg font-semibold tabular-nums">{cells[2].val}</div>
          <div className="text-[11px] text-slateMuted">
            {cells[2].label} ({cells[2].code})
          </div>
        </div>
        <div className={`rounded-lg border p-3 ${cells[3].cls}`}>
          <div className="font-display text-lg font-semibold tabular-nums">{cells[3].val}</div>
          <div className="text-[11px] text-slateMuted">
            {cells[3].label} ({cells[3].code})
          </div>
        </div>
      </div>
    </div>
  );
}
