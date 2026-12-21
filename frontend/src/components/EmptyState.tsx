import type { ReactNode } from "react";

interface EmptyStateProps {
  title: string;
  description: string;
  action?: ReactNode;
}

export function EmptyState({ title, description, action }: EmptyStateProps) {
  return (
    <div className="rounded-md border border-dashed border-borderSubtle bg-surface px-6 py-8 text-center">
      <h3 className="text-sm font-semibold text-navy">{title}</h3>
      <p className="mx-auto mt-1 max-w-lg text-xs leading-relaxed text-slateMuted">
        {description}
      </p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
