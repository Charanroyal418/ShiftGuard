import { NavLink } from "react-router-dom";
import {
  Activity,
  BarChart3,
  BookOpen,
  FileText,
  GitCompare,
  LayoutDashboard,
  Lightbulb,
  Server,
  ShieldCheck,
  X,
} from "lucide-react";

export const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/assess", label: "Clinical Assessment", icon: Activity },
  { to: "/differential", label: "Differential Research", icon: GitCompare },
  { to: "/reliability", label: "Reliability Analysis", icon: ShieldCheck },
  { to: "/explainability", label: "Explainability", icon: Lightbulb },
  { to: "/evidence", label: "Evidence Explorer", icon: BookOpen },
  { to: "/performance", label: "Model Performance", icon: BarChart3 },
  { to: "/reports", label: "Research Reports", icon: FileText },
  { to: "/system", label: "System Status", icon: Server },
] as const;

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({ mobileOpen, onCloseMobile }: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col justify-between bg-surface">
      <div>
        <div className="flex items-center justify-between border-b border-borderSubtle px-5 py-4">
          <div>
            <div className="text-base font-bold tracking-tight text-navy">ShiftGuard</div>
            <div className="text-[11px] font-medium text-slateMuted">
              Clinical AI Reliability &amp; Research
            </div>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="rounded p-1 text-slateMuted hover:bg-slate-100 lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav aria-label="Primary Navigation" className="space-y-1 px-3 py-4">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              onClick={onCloseMobile}
              className={({ isActive }) =>
                `flex items-center gap-2.5 rounded-md px-3 py-2 text-xs font-medium transition-colors ${
                  isActive
                    ? "bg-softTeal text-tealAccent"
                    : "text-slateMuted hover:bg-slate-100 hover:text-navy"
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      </div>

      <div className="border-t border-borderSubtle px-4 py-3 text-[11px] leading-snug text-slateMuted">
        <div className="font-semibold text-navy">Academic Research Prototype</div>
        <p className="mt-0.5">
          Not clinically validated. Predictions cannot replace medical evaluation.
        </p>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden w-64 shrink-0 border-r border-borderSubtle bg-surface lg:block">
        {navContent}
      </aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-navy/40"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-50 w-64 border-r border-borderSubtle bg-surface shadow-lg">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}
