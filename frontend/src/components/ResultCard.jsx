import { AnimatePresence, motion } from "framer-motion";
import { BarChart3, ExternalLink, Layers } from "lucide-react";
import { buildAssetUrl } from "../api/client";

function formatFeatureName(name) {
  return String(name || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export default function ResultCard({ result, resultRef }) {
  const isPlaced = result?.prediction === "Placed";
  const probPct =
    result?.placement_probability != null
      ? Math.max(0, Math.min(100, result.placement_probability * 100))
      : null;

  const contributions = Array.isArray(result?.feature_contributions)
    ? result.feature_contributions
    : [];
  const maxAbs = Math.max(
    ...contributions.map((c) => Math.abs(Number(c.shap_value) || 0)),
    0.0001
  );

  const waterfallSrc = result?.waterfall_plot_url
    ? buildAssetUrl(result.waterfall_plot_url, true)
    : null;

  return (
    <motion.section
      ref={resultRef}
      className="card section-card output-card"
      initial={{ opacity: 0, y: 28 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }}
      transition={{ duration: 0.6, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="card-header">
        <h2>Output Section</h2>
        {result && (
          <motion.span
            key={`${result.prediction_id || result.id}-${result.prediction}`}
            initial={{ opacity: 0, scale: 0.85 }}
            animate={{ opacity: 1, scale: 1 }}
            className={`badge ${isPlaced ? "badge-placed" : "badge-not"}`}
          >
            {result.prediction}
          </motion.span>
        )}
      </div>

      <AnimatePresence mode="wait">
        {!result ? (
          <motion.div
            key="empty"
            className="empty-state"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            <BarChart3 size={34} className="empty-icon" />
            <p>
              Enter student metrics above and click{" "}
              <strong>Predict &amp; Explain (SHAP)</strong> to view placement
              probability and local feature attributions.
            </p>
          </motion.div>
        ) : (
          <motion.div
            key={result.prediction_id || result.id || "result"}
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
          >
            {probPct !== null && (
              <div className="prob-box">
                <div className="prob-header">
                  <span>Placement Probability</span>
                  <strong className="mono">{probPct.toFixed(2)}%</strong>
                </div>
                <div className="prob-bar-wrap">
                  <motion.div
                    className={`prob-bar ${isPlaced ? "good" : "warn"}`}
                    initial={{ width: 0 }}
                    animate={{ width: `${probPct.toFixed(2)}%` }}
                    transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
                  />
                </div>
              </div>
            )}

            <div className="meta-grid">
              <div className="meta-chip">
                <span className="meta-key">Record ID</span>
                <code className="meta-val">
                  {result.prediction_id || result.id || "—"}
                </code>
              </div>
              {result.model_name && (
                <div className="meta-chip">
                  <span className="meta-key">Model</span>
                  <span className="meta-val">
                    {result.model_name} ({result.model_version || "n/a"})
                  </span>
                </div>
              )}
              {result.base_value !== undefined && (
                <div className="meta-chip">
                  <span className="meta-key">SHAP Base Value</span>
                  <code className="meta-val">
                    {Number(result.base_value).toFixed(4)}
                  </code>
                </div>
              )}
            </div>

            {(contributions.length > 0 || waterfallSrc) && (
              <div className={waterfallSrc ? "output-split" : ""}>
                {contributions.length > 0 && (
                  <div className="shap-section">
                    <h3 className="sub-heading">
                      <Layers size={15} />
                      <span>Local Feature Contributions</span>
                    </h3>
                    <div className="shap-list">
                      {contributions.map((c, idx) => {
                        const val = Number(c.shap_value) || 0;
                        const pct = Math.min(100, (Math.abs(val) / maxAbs) * 100);
                        const isPos = val >= 0;
                        return (
                          <motion.div
                            key={c.feature}
                            className="shap-row"
                            initial={{ opacity: 0, x: -10 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ duration: 0.35, delay: idx * 0.05 }}
                          >
                            <div className="shap-head">
                              <span>
                                <strong>{formatFeatureName(c.feature)}</strong>
                                <span className="muted-inline"> = {c.raw_value}</span>
                              </span>
                              <span className={isPos ? "val-pos" : "val-neg"}>
                                {isPos ? "+" : ""}
                                {val.toFixed(4)} ({c.impact})
                              </span>
                            </div>
                            <div className="shap-track">
                              <motion.div
                                className={isPos ? "shap-fill-pos" : "shap-fill-neg"}
                                initial={{ width: 0 }}
                                animate={{ width: `${pct.toFixed(1)}%` }}
                                transition={{
                                  duration: 0.55,
                                  delay: 0.08 + idx * 0.05,
                                  ease: [0.22, 1, 0.36, 1],
                                }}
                              />
                            </div>
                          </motion.div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {waterfallSrc && (
                  <div className="plot-frame">
                    <div className="plot-caption">
                      <span>SHAP Waterfall Plot</span>
                      <a
                        href={waterfallSrc}
                        target="_blank"
                        rel="noreferrer"
                        className="link-inline"
                      >
                        Open full size <ExternalLink size={13} />
                      </a>
                    </div>
                    <img
                      src={waterfallSrc}
                      alt="SHAP Waterfall Plot"
                      className="plot-img"
                      loading="lazy"
                    />
                  </div>
                )}
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </motion.section>
  );
}