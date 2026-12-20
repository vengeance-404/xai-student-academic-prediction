import { motion } from "framer-motion";
import {
  AlertCircle,
  Award,
  BookOpen,
  CalendarCheck,
  ClipboardCheck,
  Moon,
  Play,
  Sparkles,
  Wifi,
} from "lucide-react";

const FIELDS = [
  { name: "study_hours", label: "Study Hours", hint: "0–24 / day", min: 0, max: 24, step: 0.1, icon: BookOpen },
  { name: "attendance", label: "Attendance", hint: "0–100%", min: 0, max: 100, step: 0.1, icon: CalendarCheck },
  { name: "sleep_hours", label: "Sleep Hours", hint: "0–24 / day", min: 0, max: 24, step: 0.1, icon: Moon },
  { name: "internet_usage", label: "Internet Usage", hint: "0–24 / day", min: 0, max: 24, step: 0.1, icon: Wifi },
  { name: "assignments_completed", label: "Assignments Done", hint: "0–1000", min: 0, max: 1000, step: 1, icon: ClipboardCheck },
  { name: "previous_score", label: "Previous Score", hint: "0–100", min: 0, max: 100, step: 0.1, icon: Award },
];

export const HIGH_PROFILE_PRESET = {
  study_hours: 8,
  attendance: 92,
  sleep_hours: 7.5,
  internet_usage: 3,
  assignments_completed: 12,
  previous_score: 84,
};

export const LOW_PROFILE_PRESET = {
  study_hours: 2,
  attendance: 45,
  sleep_hours: 5,
  internet_usage: 9,
  assignments_completed: 2,
  previous_score: 40,
};

export default function StudentForm({
  values,
  onChange,
  onApplyPreset,
  generatePlot,
  onTogglePlot,
  onPredict,
  onExplain,
  loadingMode,
  fieldErrors,
  formError,
}) {
  const isBusy = loadingMode !== null;

  return (
    <motion.section
      className="card section-card"
      initial={{ opacity: 0, y: 24 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }}
      transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="card-header">
        <h2>Input Section</h2>
        <div className="preset-bar">
          <span className="preset-label">Presets:</span>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => onApplyPreset(HIGH_PROFILE_PRESET)}
            disabled={isBusy}
          >
            High Profile
          </button>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => onApplyPreset(LOW_PROFILE_PRESET)}
            disabled={isBusy}
          >
            Low Profile
          </button>
        </div>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          onExplain();
        }}
        noValidate
      >
        <div className="form-grid">
          {FIELDS.map(({ name, label, hint, min, max, step, icon: Icon }, idx) => (
            <motion.label
              key={name}
              className="field-label"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35, delay: 0.12 + idx * 0.04 }}
            >
              <span className="field-title">
                <Icon size={14} className="field-icon" />
                <span>{label}</span>
                <span className="field-hint">{hint}</span>
              </span>
              <input
                type="number"
                name={name}
                min={min}
                max={max}
                step={step}
                value={values[name]}
                onChange={(e) => onChange(name, e.target.value)}
                className={fieldErrors[name] ? "has-error" : ""}
                required
              />
              <span className="field-err">{fieldErrors[name] || ""}</span>
            </motion.label>
          ))}
        </div>

        <div className="form-footer">
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={generatePlot}
              onChange={(e) => onTogglePlot(e.target.checked)}
              disabled={isBusy}
            />
            <span>Generate local SHAP waterfall PNG on Explain</span>
          </label>

          <div className="btn-row">
            <motion.button
              type="button"
              className="btn btn-secondary"
              onClick={onPredict}
              disabled={isBusy}
              whileHover={!isBusy ? { y: -2 } : undefined}
              whileTap={!isBusy ? { scale: 0.98 } : undefined}
            >
              <Play size={15} />
              <span>{loadingMode === "predict" ? "Predicting..." : "Predict Only"}</span>
            </motion.button>

            <motion.button
              type="submit"
              className="btn btn-primary"
              disabled={isBusy}
              whileHover={!isBusy ? { y: -2 } : undefined}
              whileTap={!isBusy ? { scale: 0.98 } : undefined}
            >
              <Sparkles size={15} />
              <span>
                {loadingMode === "explain"
                  ? "Analyzing SHAP..."
                  : "Predict & Explain (SHAP)"}
              </span>
            </motion.button>
          </div>
        </div>

        {formError && (
          <motion.div
            className="alert"
            role="alert"
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <AlertCircle size={16} />
            <span>{formError}</span>
          </motion.div>
        )}
      </form>
    </motion.section>
  );
}