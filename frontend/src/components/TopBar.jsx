import { motion } from "framer-motion";
import { BarChart2, Database, RefreshCw } from "lucide-react";

export default function TopBar({
  health,
  onRefreshHealth,
  historyCount,
  onOpenDatabase,
  onOpenGlobalShap,
}) {
  const dotClass =
    health.state === "ok"
      ? "status-dot ok"
      : health.state === "err"
      ? "status-dot err"
      : "status-dot loading";

  return (
    <motion.nav
      className="top-bar"
      aria-label="Workspace actions"
      initial={{ opacity: 0, y: -12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="status-chip" title={health.text} role="status">
        <span className={dotClass} />
        <span className="status-label">{health.text}</span>
        <button
          type="button"
          className="icon-btn"
          onClick={onRefreshHealth}
          aria-label="Recheck backend health"
        >
          <RefreshCw size={13} />
        </button>
      </div>

      <div className="top-actions">
        <button
          type="button"
          className="nav-pill"
          onClick={onOpenGlobalShap}
        >
          <BarChart2 size={15} />
          <span>Global SHAP</span>
        </button>

        <button
          type="button"
          className="nav-pill nav-pill-accent"
          onClick={onOpenDatabase}
        >
          <Database size={15} />
          <span>View Database</span>
          {historyCount > 0 && (
            <span className="count-badge">{historyCount}</span>
          )}
        </button>
      </div>
    </motion.nav>
  );
}