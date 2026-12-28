import type { ReactNode } from "react";

interface EmptyStateProps {
  title: string;
  description: string;
  action?: ReactNode;
}

export function EmptyState({ title, description, action }: EmptyStateProps) {
  return (
    <div className="rounded-xl border border-borderSubtle bg-surface px-6 py-10 text-center shadow-card">
      <h3 className="text-sm font-semibold text-navy">{title}</h3>
      <p className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed text-slateMuted">
        {description}
      </p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
