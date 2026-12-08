import { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, AlertTriangle, AudioWaveform, Clock3, Layers, RefreshCw } from "lucide-react";
import { fetchBootstrapData, runCompare, runPredict } from "./api/client";
import { ApiKeyModal } from "./components/ApiKeyModal";
import { AudioInputBar } from "./components/AudioInputBar";
import { ConfidencePanel } from "./components/ConfidencePanel";
import { MusicologyPanel } from "./components/MusicologyPanel";
import { StudioHeader } from "./components/StudioHeader";
import { WaveformTimeline } from "./components/WaveformTimeline";
import type {
  CompareResponse,
  HealthResponse,
  ModelInfo,
  PredictionResponse,
  SampleInfo,
} from "./types/api";

function getInitialUrlParams(): { mode: "single" | "compare"; model: string } {
  const sp = new URLSearchParams(window.location.search);
  const mode = sp.get("mode") === "compare" ? "compare" : "single";
  const model = sp.get("model") ?? "";
  return { mode, model };
}

export function App() {
  const initial = useMemo(getInitialUrlParams, []);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [samples, setSamples] = useState<SampleInfo[]>([]);
  const [bootLoading, setBootLoading] = useState(true);
  const [bootError, setBootError] = useState<string | null>(null);

  const [mode, setMode] = useState<"single" | "compare">(initial.mode);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [modelAId, setModelAId] = useState(initial.model || "fusion_crnn_cnn14");
  const [modelBId, setModelBId] = useState("crnn_only");
  const [thresholdOffset, setThresholdOffset] = useState(0);
  const [useTta, setUseTta] = useState(false);

  const [geminiKey, setGeminiKey] = useState("");
  const [disableServerGemini, setDisableServerGemini] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<PredictionResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);

  const [objectAudioUrl, setObjectAudioUrl] = useState<string | null>(null);
  const requestAbortRef = useRef<AbortController | null>(null);

  const loadBootstrap = () => {
    const ctrl = new AbortController();
    setBootLoading(true);
    setBootError(null);
    fetchBootstrapData(ctrl.signal)
      .then(({ health: h, models: m, samples: s }) => {
        setHealth(h);
        setModels(m);
        setSamples(s);
        const validA = m.find((x) => x.id === modelAId) ?? m.find((x) => x.is_default) ?? m[0];
        if (validA) setModelAId(validA.id);
        const validB = m.find((x) => x.id !== (validA?.id ?? "")) ?? m[0];
        if (validB) setModelBId(validB.id);
        const defaultSample = s.find((x) => x.id.startsWith("k3_01")) ?? s[0];
        if (defaultSample && !selectedSampleId && !uploadedFile) {
          setSelectedSampleId(defaultSample.id);
        }
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setBootError(err instanceof Error ? err.message : "Không kết nối được với máy chủ ứng dụng. Vui lòng thử lại.");
      })
      .finally(() => setBootLoading(false));
    return ctrl;
  };

  useEffect(() => {
    const ctrl = loadBootstrap();
    return () => ctrl.abort();
    // Bootstrap loads static model & sample catalogs once on mount.
  }, []);

  useEffect(() => {
    if (!uploadedFile) {
      setObjectAudioUrl(null);
      return;
    }
    const url = URL.createObjectURL(uploadedFile);
    setObjectAudioUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [uploadedFile]);

  useEffect(() => {
    const sp = new URLSearchParams(window.location.search);
    sp.set("mode", mode);
    if (modelAId) sp.set("model", modelAId);
    const nextUrl = `${window.location.pathname}?${sp.toString()}`;
    window.history.replaceState(null, "", nextUrl);
  }, [mode, modelAId]);

  const executeAnalysis = (overrideSampleId?: string) => {
    if (isAnalyzing) return;
    requestAbortRef.current?.abort();
    const ctrl = new AbortController();
    requestAbortRef.current = ctrl;

    const effSample = overrideSampleId ?? selectedSampleId;
    const effFile = overrideSampleId ? null : uploadedFile;
    setIsAnalyzing(true);
    setAnalyzeError(null);

    if (mode === "compare") {
      runCompare(
        {
          file: effFile,
          sampleId: effSample,
          modelAId,
          modelBId,
          thresholdOffset,
          useTta,
          geminiKey,
          disableGemini: disableServerGemini,
        },
        ctrl.signal
      )
        .then((res) => {
          setCompareResult(res);
          setSingleResult(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setAnalyzeError(err instanceof Error ? err.message : "Chưa thể so sánh bản nhạc lúc này. Vui lòng thử lại.");
        })
        .finally(() => setIsAnalyzing(false));
    } else {
      runPredict(
        {
          file: effFile,
          sampleId: effSample,
          modelId: modelAId,
          thresholdOffset,
          useTta,
          geminiKey,
          disableGemini: disableServerGemini,
        },
        ctrl.signal
      )
        .then((res) => {
          setSingleResult(res);
          setCompareResult(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setAnalyzeError(err instanceof Error ? err.message : "Chưa thể nhận diện bản nhạc lúc này. Vui lòng thử lại.");
        })
        .finally(() => setIsAnalyzing(false));
    }
  };

  const activePrimary = mode === "compare" ? compareResult?.result_a ?? null : singleResult;
  const activeSecondary = mode === "compare" ? compareResult?.result_b ?? null : null;

  const activeAudioUrl = useMemo(() => {
    if (activePrimary?.sample_id) {
      return `/api/samples/${encodeURIComponent(activePrimary.sample_id)}/audio`;
    }
    return objectAudioUrl;
  }, [activePrimary?.sample_id, objectAudioUrl]);

  const handleModeChange = (nextMode: "single" | "compare") => {
    setMode(nextMode);
    if (nextMode === "compare" && modelAId === modelBId) {
      const alt = models.find((m) => m.id !== modelAId);
      if (alt) setModelBId(alt.id);
    }
  };

  const handleModelAChange = (nextId: string) => {
    if (mode === "compare" && nextId === modelBId && models.length >= 2) {
      const alt = models.find((m) => m.id !== nextId && m.id === modelAId) ?? models.find((m) => m.id !== nextId);
      if (alt) setModelBId(alt.id);
    }
    setModelAId(nextId);
  };

  const handleModelBChange = (nextId: string) => {
    if (mode === "compare" && nextId === modelAId && models.length >= 2) {
      const alt = models.find((m) => m.id !== nextId && m.id === modelBId) ?? models.find((m) => m.id !== nextId);
      if (alt) setModelAId(alt.id);
    }
    setModelBId(nextId);
  };

  return (
    <div className="studio-shell">
      <StudioHeader
        mode={mode}
        onModeChange={handleModeChange}
        hasGeminiKey={Boolean(geminiKey)}
        serverGeminiConfigured={Boolean(health?.gemini_configured) && !disableServerGemini}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <main className="studio-main">
        {bootError && (
          <div className="banner-err" role="alert">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
              <AlertCircle size={16} />
              {bootError}
            </span>
            <button type="button" className="btn" onClick={() => loadBootstrap()}>
              <RefreshCw size={14} /> Thử kết nối lại
            </button>
          </div>
        )}

        {!bootLoading && !bootError && models.length === 0 && (
          <div className="banner-warn" role="status">
            <AlertTriangle size={16} style={{ flexShrink: 0 }} />
            <span>
              Chưa tìm thấy tệp trọng số mô hình (<code>weights/fusion_mir_12_fp16.pt</code>). Hãy tải tệp trọng số
              đặt vào thư mục <code>weights/</code> (hoặc khai báo <code>MIR_BUNDLE_PATH</code> trong{" "}
              <code>.env</code>) rồi khởi động lại ứng dụng.
            </span>
          </div>
        )}

        <AudioInputBar
          mode={mode}
          models={models}
          samples={samples}
          selectedSampleId={selectedSampleId}
          uploadedFile={uploadedFile}
          modelAId={modelAId}
          modelBId={modelBId}
          thresholdOffset={thresholdOffset}
          useTta={useTta}
          isSubmitting={isAnalyzing || bootLoading}
          ffmpegAvailable={Boolean(health?.ffmpeg_available)}
          onSelectSample={(id) => {
            setUploadedFile(null);
            setSelectedSampleId(id);
          }}
          onSelectFile={(f) => {
            setSelectedSampleId(null);
            setUploadedFile(f);
          }}
          onModelAChange={handleModelAChange}
          onModelBChange={handleModelBChange}
          onThresholdOffsetChange={setThresholdOffset}
          onUseTtaChange={setUseTta}
          onAnalyze={() => executeAnalysis()}
        />

        {analyzeError && (
          <div className="banner-err" role="alert">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
              <AlertCircle size={16} />
              {analyzeError}
            </span>
            <button type="button" className="btn" onClick={() => executeAnalysis()}>
              <RefreshCw size={14} /> Chạy lại
            </button>
          </div>
        )}

        {isAnalyzing && (
          <section className="rack-panel" aria-busy="true" aria-label="Đang xử lý âm thanh">
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div className="skeleton-box" style={{ width: "36%" }} />
              <div className="skeleton-box" style={{ height: 86 }} />
              <div className="skeleton-box" style={{ height: 28, width: "92%" }} />
              <div className="skeleton-box" style={{ height: 28, width: "86%" }} />
            </div>
          </section>
        )}

        {!isAnalyzing && !activePrimary && !bootLoading && (
          <section className="rack-panel empty-state">
            <div className="brand-mark" aria-hidden="true">
              <AudioWaveform size={22} />
            </div>
            <h2 style={{ margin: 0, fontSize: 18 }}>
              {mode === "compare" ? "Chọn bản nhạc để so sánh 2 mô hình" : "Chọn một bản nhạc để bắt đầu"}
            </h2>
            <p>
              Tải tệp nhạc từ máy hoặc chọn một bài mẫu ở trên, rồi bấm{" "}
              <strong>{mode === "compare" ? "So sánh 2 mô hình" : "Nhận diện nhạc cụ"}</strong> để nghe và xem các
              nhạc cụ góp mặt trong bản thu.
            </p>
            {samples[0] && (
              <button
                type="button"
                className="btn"
                disabled={models.length === 0 || isAnalyzing}
                onClick={() => {
                  const id = selectedSampleId ?? (samples.find((s) => s.id.startsWith("k3_01")) ?? samples[0])?.id;
                  if (id) {
                    setUploadedFile(null);
                    setSelectedSampleId(id);
                    executeAnalysis(id);
                  }
                }}
              >
                {mode === "compare" ? "So sánh thử bài hòa tấu mẫu" : "Nghe & nhận diện thử bài mẫu"}
              </button>
            )}
          </section>
        )}

        {!isAnalyzing && activePrimary && (
          <>
            <section className="rack-panel" aria-label="Nhạc cụ nhận diện được">
              <div className="rack-header" style={{ marginBottom: 10 }}>
                <div>
                  <h2 className="rack-title">
                    <Layers size={16} color="var(--accent-amber)" />
                    Nhạc cụ nhận diện được ({activePrimary.detected_instruments.length})
                  </h2>
                  <p className="rack-subtitle">
                    {mode === "compare" && activeSecondary
                      ? `${activePrimary.model.short_label}: ${activePrimary.detected_instruments.length} nhạc cụ · ${activeSecondary.model.short_label}: ${activeSecondary.detected_instruments.length} nhạc cụ`
                      : activePrimary.model.name}
                  </p>
                </div>
                <span className="status-pill mono-num">
                  <Clock3 size={13} />{" "}
                  {(
                    ((mode === "compare" && activeSecondary
                      ? activePrimary.latency_ms + activeSecondary.latency_ms
                      : activePrimary.latency_ms) / 1000)
                  ).toFixed(1)}{" "}
                  giây
                </span>
              </div>

              <div className="kpi-strip">
                {activePrimary.detected_instruments.length === 0 ? (
                  <span style={{ fontSize: 13, color: "var(--text-muted)" }}>
                    Chưa nhận diện rõ nhạc cụ nào trong đoạn nhạc này. Bạn có thể mở Tùy chỉnh nâng cao để tăng độ
                    nhạy lên nhé.
                  </span>
                ) : (
                  activePrimary.detected_instruments.map((d) => (
                    <div key={d.instrument} className="detected-pill">
                      <span className="swatch-dot" style={{ backgroundColor: d.color }} />
                      <span>{d.display_name}</span>
                      <span className="mono-num" style={{ color: "var(--accent-amber)" }}>
                        {Math.round(d.max_prob * 100)}%
                      </span>
                    </div>
                  ))
                )}
              </div>
            </section>

            <WaveformTimeline
              audioUrl={activeAudioUrl}
              sourceName={activePrimary.source_name}
              durationS={activePrimary.duration_s}
              peaks={activePrimary.waveform_peaks}
              detected={activePrimary.detected_instruments}
              allScores={activePrimary.all_scores}
              timeline={activePrimary.frame_timeline}
              supportsTimeline={activePrimary.model.supports_timeline}
            />

            <div className="analysis-split">
              <ConfidencePanel
                mode={mode}
                modelA={activePrimary.model}
                scoresA={activePrimary.all_scores}
                modelB={activeSecondary?.model}
                scoresB={activeSecondary?.all_scores}
              />

              <MusicologyPanel
                explanation={compareResult?.explanation ?? activePrimary.explanation}
                cards={activePrimary.knowledge_cards}
              />
            </div>
          </>
        )}
      </main>

      <ApiKeyModal
        open={settingsOpen}
        initialKey={geminiKey}
        onSave={(key) => {
          setGeminiKey(key);
          setDisableServerGemini(!key);
        }}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
}
export default App;
