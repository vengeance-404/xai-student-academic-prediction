import { useEffect } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Eye, X } from "lucide-react";

export default function DatabaseDrawer({
  isOpen,
  onClose,
  items,
  loading,
  error,
  onInspect,
  inspectingId,
}) {
  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e) => {
      if (e.key === "Escape") onClose();
    };
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.body.style.overflow = "";
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [isOpen, onClose]);

  return (
    <AnimatePresence>
      {isOpen && (
        <div
          className="overlay-root"
          role="dialog"
          aria-modal="true"
          aria-label="Stored Predictions"
        >
          <motion.div
            className="overlay-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
          />

          <motion.aside
            className="drawer-panel drawer-panel-clean"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 320, damping: 32 }}
          >
            <div className="drawer-close-row">
              <button
                type="button"
                className="icon-close-btn"
                onClick={onClose}
                aria-label="Close database view"
              >
                <X size={18} />
              </button>
            </div>

            <div className="panel-body panel-body-clean">
              {error && <p className="empty-text">Failed to load records: {error}</p>}
              {!error && loading && items.length === 0 && (
                <p className="empty-text">Loading stored records...</p>
              )}
              {!error && !loading && items.length === 0 && (
                <p className="empty-text">No predictions stored yet.</p>
              )}

              {items.length > 0 && (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Prediction</th>
                        <th>Prob</th>
                        <th>Study / Att / Prev</th>
                        <th>Assign</th>
                        <th>SHAP</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {items.map((item, idx) => {
                        const f = item.features || {};
                        const prob =
                          item.placement_probability != null
                            ? `${(item.placement_probability * 100).toFixed(1)}%`
                            : "—";
                        const isPlaced = item.prediction === "Placed";
                        return (
                          <motion.tr
                            key={item.id}
                            initial={{ opacity: 0, y: 8 }}
                            animate={{ opacity: 1, y: 0 }}
                            transition={{ delay: idx * 0.03 }}
                          >
                            <td>
                              <span
                                className={`badge ${
                                  isPlaced ? "badge-placed" : "badge-not"
                                }`}
                              >
                                {item.prediction}
                              </span>
                            </td>
                            <td className="mono">{prob}</td>
                            <td className="mono">
                              {f.study_hours}h / {f.attendance}% / {f.previous_score}
                            </td>
                            <td className="mono">{f.assignments_completed}</td>
                            <td>{item.has_explanation ? "Yes" : "No"}</td>
                            <td>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                onClick={() => onInspect(item.id)}
                                disabled={inspectingId === item.id}
                              >
                                <Eye size={13} />
                                <span>
                                  {inspectingId === item.id ? "Loading..." : "Inspect"}
                                </span>
                              </button>
                            </td>
                          </motion.tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </motion.aside>
        </div>
      )}
    </AnimatePresence>
  );
}