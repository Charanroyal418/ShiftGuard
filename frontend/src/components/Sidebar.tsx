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
  { to: "/", label: "Overview", icon: LayoutDashboard, group: "Start" },
  { to: "/assess", label: "Patient Assessment", icon: Activity, group: "Start" },
  { to: "/reliability", label: "Result Reliability", icon: ShieldCheck, group: "Understand Results" },
  { to: "/explainability", label: "What Influenced the Result?", icon: Lightbulb, group: "Understand Results" },
  { to: "/reports", label: "Assessment Reports", icon: FileText, group: "Understand Results" },
  { to: "/evidence", label: "Medical Research", icon: BookOpen, group: "Research" },
  { to: "/differential", label: "Compare Medical Conditions", icon: GitCompare, group: "Research" },
  { to: "/performance", label: "How Well the Models Perform", icon: BarChart3, group: "Evaluation" },
  { to: "/system", label: "System Health", icon: Server, group: "Evaluation" },
] as const;

const NAV_GROUPS = ["Start", "Understand Results", "Research", "Evaluation"] as const;

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({ mobileOpen, onCloseMobile }: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col bg-surface">
      <div className="flex h-16 items-center justify-between border-b border-borderSubtle px-5">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-tealAccent text-xs font-bold text-white">
            S
          </span>
          <div>
            <div className="font-display text-sm font-semibold tracking-tight text-navy">
              ShiftGuard
            </div>
            <div className="text-[11px] text-slateMuted">Cardiac Risk &amp; Safety</div>
          </div>
        </div>
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close navigation menu"
          className="rounded-lg p-1 text-slateMuted hover:bg-zinc-100 lg:hidden"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <nav aria-label="Primary Navigation" className="flex-1 space-y-6 overflow-y-auto px-3 py-5">
        {NAV_GROUPS.map((group) => (
          <div key={group}>
            <div className="px-3 pb-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              {group}
            </div>
            <div className="space-y-0.5">
              {NAV_ITEMS.filter((item) => item.group === group).map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === "/"}
                  onClick={onCloseMobile}
                  className={({ isActive }) =>
                    `flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
                      isActive
                        ? "bg-softTeal text-tealAccent"
                        : "text-slateMuted hover:bg-zinc-100/70 hover:text-navy"
                    }`
                  }
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span className="truncate">{label}</span>
                </NavLink>
              ))}
            </div>
          </div>
        ))}
      </nav>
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
            className="fixed inset-0 bg-zinc-950/30 backdrop-blur-[1px]"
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
