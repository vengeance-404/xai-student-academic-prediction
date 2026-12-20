import { useCallback, useEffect, useRef, useState } from "react";
import { MotionConfig } from "framer-motion";
import { api } from "./api/client";
import TopBar from "./components/TopBar";
import Header from "./components/Header";
import StudentForm from "./components/StudentForm";
import ResultCard from "./components/ResultCard";
import DatabaseDrawer from "./components/DatabaseDrawer";
import GlobalShapModal from "./components/GlobalShapModal";

const DEFAULT_VALUES = {
  study_hours: 6,
  attendance: 85,
  sleep_hours: 7,
  internet_usage: 4,
  assignments_completed: 9,
  previous_score: 75,
};

export default function App() {
  const [formValues, setFormValues] = useState(DEFAULT_VALUES);
  const [generatePlot, setGeneratePlot] = useState(false);
  const [loadingMode, setLoadingMode] = useState(null);
  const [fieldErrors, setFieldErrors] = useState({});
  const [formError, setFormError] = useState("");
  const [result, setResult] = useState(null);

  const [isDbOpen, setIsDbOpen] = useState(false);
  const [isGlobalOpen, setIsGlobalOpen] = useState(false);

  const [health, setHealth] = useState({
    state: "loading",
    text: "Checking backend...",
  });

  const [history, setHistory] = useState({
    items: [],
    loading: false,
    error: "",
  });
  const [inspectingId, setInspectingId] = useState(null);

  const [globalShap, setGlobalShap] = useState({
    data: null,
    loading: false,
    error: "",
  });

  const resultRef = useRef(null);

  const scrollToOutput = () => {
    setTimeout(() => {
      resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 80);
  };

  const loadHealth = useCallback(async () => {
    setHealth({ state: "loading", text: "Checking backend..." });
    try {
      const data = await api.getHealth();
      if (data.status === "ok") {
        setHealth({
          state: "ok",
          text: `${data.artifacts?.model_name || "Model"} · ${
            data.database?.latency_ms ?? "?"
          }ms`,
        });
      } else {
        setHealth({ state: "err", text: `Degraded (${data.status})` });
      }
    } catch {
      setHealth({ state: "err", text: "Backend unreachable" });
    }
  }, []);

  const loadHistory = useCallback(async () => {
    setHistory((prev) => ({ ...prev, loading: true, error: "" }));
    try {
      const data = await api.getHistory(20);
      setHistory({
        items: Array.isArray(data.items) ? data.items : [],
        loading: false,
        error: "",
      });
    } catch (err) {
      setHistory((prev) => ({ ...prev, loading: false, error: err.message }));
    }
  }, []);

  const loadGlobalShap = useCallback(async () => {
    setGlobalShap((prev) => ({ ...prev, loading: true, error: "" }));
    try {
      const data = await api.getGlobalShap();
      setGlobalShap({ data, loading: false, error: "" });
    } catch (err) {
      setGlobalShap((prev) => ({ ...prev, loading: false, error: err.message }));
    }
  }, []);

  useEffect(() => {
    loadHealth();
    loadHistory();
  }, [loadHealth, loadHistory]);

  const handleOpenDatabase = () => {
    setIsDbOpen(true);
    loadHistory();
  };

  const handleOpenGlobalShap = () => {
    setIsGlobalOpen(true);
    if (!globalShap.data) loadGlobalShap();
  };

  const handleFieldChange = (name, value) => {
    setFormValues((prev) => ({ ...prev, [name]: value }));
    if (fieldErrors[name]) {
      setFieldErrors((prev) => {
        const next = { ...prev };
        delete next[name];
        return next;
      });
    }
  };

  const buildPayload = (includePlotFlag = false) => {
    const payload = {
      study_hours: Number(formValues.study_hours),
      attendance: Number(formValues.attendance),
      sleep_hours: Number(formValues.sleep_hours),
      internet_usage: Number(formValues.internet_usage),
      assignments_completed: Number(formValues.assignments_completed),
      previous_score: Number(formValues.previous_score),
    };
    if (includePlotFlag) payload.generate_plot = generatePlot;
    return payload;
  };

  const runAction = async (mode) => {
    setFieldErrors({});
    setFormError("");
    setLoadingMode(mode);
    try {
      const data =
        mode === "explain"
          ? await api.explain(buildPayload(true))
          : await api.predict(buildPayload(false));

      setResult(data);
      loadHistory();
      scrollToOutput();
    } catch (err) {
      setFormError(err.message || "Request failed");
      if (err.details && typeof err.details === "object") {
        setFieldErrors(err.details);
      }
    } finally {
      setLoadingMode(null);
    }
  };

  const handleInspect = async (id) => {
    setFieldErrors({});
    setFormError("");
    setInspectingId(id);
    try {
      const data = await api.getPredictionById(id);
      if (data.features) setFormValues(data.features);

      const display = data.explanation
        ? {
            ...data.explanation,
            placement_probability: data.placement_probability,
            model_name: data.model_name,
            model_version: data.model_version,
            waterfall_plot_url: data.explanation.waterfall_plot_path
              ? `/explanations/global/plots/${data.explanation.waterfall_plot_path}`
              : null,
          }
        : data;

      setResult(display);
      setIsDbOpen(false);
      scrollToOutput();
    } catch (err) {
      setFormError(`Failed to inspect record: ${err.message}`);
    } finally {
      setInspectingId(null);
    }
  };

  return (
    <MotionConfig reducedMotion="user">
      <div className="app-shell">
        <div className="container">
          <TopBar
            health={health}
            onRefreshHealth={loadHealth}
            historyCount={history.items.length}
            onOpenDatabase={handleOpenDatabase}
            onOpenGlobalShap={handleOpenGlobalShap}
          />

          <Header />

          <main className="stacked-main">
            <StudentForm
              values={formValues}
              onChange={handleFieldChange}
              onApplyPreset={(preset) => {
                setFieldErrors({});
                setFormError("");
                setFormValues(preset);
              }}
              generatePlot={generatePlot}
              onTogglePlot={setGeneratePlot}
              onPredict={() => runAction("predict")}
              onExplain={() => runAction("explain")}
              loadingMode={loadingMode}
              fieldErrors={fieldErrors}
              formError={formError}
            />

            <ResultCard result={result} resultRef={resultRef} />
          </main>
        </div>

        <DatabaseDrawer
          isOpen={isDbOpen}
          onClose={() => setIsDbOpen(false)}
          items={history.items}
          loading={history.loading}
          error={history.error}
          onRefresh={loadHistory}
          onInspect={handleInspect}
          inspectingId={inspectingId}
        />

        <GlobalShapModal
          isOpen={isGlobalOpen}
          onClose={() => setIsGlobalOpen(false)}
          data={globalShap.data}
          loading={globalShap.loading}
          error={globalShap.error}
          onRefresh={loadGlobalShap}
        />
      </div>
    </MotionConfig>
  );
}