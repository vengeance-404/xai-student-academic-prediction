import { useEffect } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { BarChart2, ExternalLink, RefreshCw, X } from "lucide-react";
import { buildAssetUrl } from "../api/client";

export default function GlobalShapModal({
  isOpen,
  onClose,
  data,
  loading,
  error,
  onRefresh,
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

  const importance = data?.feature_importance || [];
  const maxVal = Math.max(
    ...importance.map((r) => Number(r.mean_absolute_shap) || 0),
    0.0001
  );

  const plots = (data?.plots || []).filter(
    (p) =>
      p.filename === "shap_feature_importance.png" ||
      p.filename === "shap_summary.png"
  );

  return (
    <AnimatePresence>
      {isOpen && (
        <div className="overlay-root overlay-center" role="dialog" aria-modal="true" aria-label="Global SHAP Feature Importance">
          <motion.div
            className="overlay-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
          />

          <motion.div
            className="modal-panel"
            initial={{ opacity: 0, scale: 0.94, y: 18 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.94, y: 18 }}
            transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
          >
            <div className="panel-header">
              <div className="heading-with-icon">
                <BarChart2 size={18} className="field-icon" />
                <h2>Global SHAP Feature Importance</h2>
              </div>
              <div className="panel-actions">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={onRefresh}
                  disabled={loading}
                >
                  <RefreshCw size={14} className={loading ? "spin" : ""} />
                  <span>Refresh</span>
                </button>
                <button
                  type="button"
                  className="icon-close-btn"
                  onClick={onClose}
                  aria-label="Close global SHAP view"
                >
                  <X size={18} />
                </button>
              </div>
            </div>

            <div className="panel-body">
              {error && <p className="empty-text">Failed to load global SHAP: {error}</p>}
              {!error && loading && !data && (
                <p className="empty-text">Loading global SHAP metrics...</p>
              )}

              {!error && data && (
                <>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Feature</th>
                          <th>Relative Impact</th>
                          <th>Mean |SHAP|</th>
                        </tr>
                      </thead>
                      <tbody>
                        {importance.map((row, idx) => {
                          const val = Number(row.mean_absolute_shap) || 0;
                          const pct = (val / maxVal) * 100;
                          return (
                            <tr key={row.feature}>
                              <td><strong>{row.feature}</strong></td>
                              <td style={{ width: "45%" }}>
                                <div className="shap-track">
                                  <motion.div
                                    className="shap-fill-global"
                                    initial={{ width: 0 }}
                                    animate={{ width: `${pct.toFixed(1)}%` }}
                                    transition={{ duration: 0.5, delay: idx * 0.05 }}
                                  />
                                </div>
                              </td>
                              <td className="mono">{val.toFixed(4)}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  {plots.length > 0 && (
                    <div className="plots-grid">
                      {plots.map((p) => {
                        const imgUrl = buildAssetUrl(p.url);
                        return (
                          <div key={p.filename} className="plot-frame">
                            <div className="plot-caption">
                              <span className="mono">{p.filename}</span>
                              <a
                                href={imgUrl}
                                target="_blank"
                                rel="noreferrer"
                                className="link-inline"
                              >
                                Open <ExternalLink size={13} />
                              </a>
                            </div>
                            <img
                              src={imgUrl}
                              alt={p.filename}
                              className="plot-img"
                              loading="lazy"
                            />
                          </div>
                        );
                      })}
                    </div>
                  )}
                </>
              )}
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}