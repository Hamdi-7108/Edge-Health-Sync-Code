import {
  Activity,
  BarChart3,
  BrainCircuit,
  Database,
  FlaskConical,
  Gauge,
  GitCompare,
  History,
  LayoutDashboard,
  Settings,
  Sparkles
} from "lucide-react";
import { NavLink, Outlet } from "react-router-dom";
import { cn } from "../lib/utils";

const navItems = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/deployment", label: "AI Deployment Advisor", icon: BrainCircuit },
  { to: "/datasets", label: "Datasets", icon: Database },
  { to: "/experiments/new", label: "New Experiment", icon: FlaskConical },
  { to: "/training", label: "Live Training", icon: Activity },
  { to: "/results", label: "Results", icon: BarChart3 },
  { to: "/synthetic", label: "Synthetic Viewer", icon: Sparkles },
  { to: "/history", label: "History", icon: History },
  { to: "/compare", label: "Compare", icon: GitCompare },
  { to: "/resources", label: "Resources", icon: Gauge },
  { to: "/settings", label: "Settings", icon: Settings }
];

export function Layout() {
  return (
    <div className="min-h-screen">
      <aside className="fixed inset-y-0 left-0 hidden w-72 border-r border-line bg-slate-950/70 p-5 backdrop-blur-xl lg:block">
        <div className="mb-8 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-teal-300 text-slate-950">
            <Sparkles size={20} />
          </div>
          <div>
            <p className="font-semibold text-white">Edge Health Synth</p>
            <p className="text-xs text-slate-500">Agent-assisted edge health</p>
          </div>
        </div>
        <nav className="space-y-1">
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-3 rounded-md px-3 py-2 text-sm text-slate-400 transition hover:bg-white/5 hover:text-white",
                  isActive && "bg-white/10 text-white"
                )
              }
            >
              <item.icon size={17} />
              {item.label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className="min-w-0 overflow-x-hidden px-4 py-5 md:px-8 lg:ml-72">
        <div className="mx-auto min-w-0 max-w-7xl">
          <header className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-slate-950/50 px-4 py-3 backdrop-blur-lg lg:hidden">
            <span className="font-semibold text-white">Edge Health Synth</span>
            <span className="shrink-0 rounded-full border border-line bg-white/5 px-2.5 py-1 text-xs text-slate-400 sm:ml-4">Research prototype</span>
          </header>
          <Outlet />
        </div>
      </main>
    </div>
  );
}
