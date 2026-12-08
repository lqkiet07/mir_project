import { useRef, useState } from "react";
import { ChevronDown, Disc3, Play, SlidersHorizontal, UploadCloud } from "lucide-react";
import type { ModelInfo, SampleInfo } from "../types/api";

interface AudioInputBarProps {
  mode: "single" | "compare";
  models: ModelInfo[];
  samples: SampleInfo[];
  selectedSampleId: string | null;
  uploadedFile: File | null;
  modelAId: string;
  modelBId: string;
  thresholdOffset: number;
  useTta: boolean;
  isSubmitting: boolean;
  ffmpegAvailable: boolean;
  onSelectSample: (sampleId: string) => void;
  onSelectFile: (file: File) => void;
  onModelAChange: (id: string) => void;
  onModelBChange: (id: string) => void;
  onThresholdOffsetChange: (val: number) => void;
  onUseTtaChange: (val: boolean) => void;
  onAnalyze: () => void;
}

function formatSensitivityLabel(offset: number): string {
  if (offset <= -0.15) return "Rất nhạy";
  if (offset < 0) return "Nhạy hơn";
  if (offset === 0) return "Cân bằng";
  if (offset < 0.15) return "Chặt hơn";
  return "Rất chặt";
}

function selectCuratedSamples(samples: SampleInfo[], selectedSampleId: string | null): SampleInfo[] {
  const k3 = samples.filter((s) => s.k === 3).slice(0, 3);
  const k2 = samples.filter((s) => s.k === 2).slice(0, 2);
  const k1 = samples.filter((s) => s.k === 1).slice(0, 1);
  const curated = [...k3, ...k2, ...k1];
  const seen = new Set(curated.map((s) => s.id));
  for (const s of samples) {
    if (curated.length >= 6) break;
    if (!seen.has(s.id)) {
      curated.push(s);
      seen.add(s.id);
    }
  }
  if (selectedSampleId && !seen.has(selectedSampleId)) {
    const active = samples.find((s) => s.id === selectedSampleId);
    if (active) {
      return [...curated.slice(0, 5), active];
    }
  }
  return curated;
}

export function AudioInputBar({
  mode,
  models,
  samples,
  selectedSampleId,
  uploadedFile,
  modelAId,
  modelBId,
  thresholdOffset,
  useTta,
  isSubmitting,
  ffmpegAvailable,
  onSelectSample,
  onSelectFile,
  onModelAChange,
  onModelBChange,
  onThresholdOffsetChange,
  onUseTtaChange,
  onAnalyze,
}: AudioInputBarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [showAllSamples, setShowAllSamples] = useState(false);

  const visibleSamples = showAllSamples ? samples : selectCuratedSamples(samples, selectedSampleId);
  const selectedModelA = models.find((m) => m.id === modelAId);
  const selectedModelB = models.find((m) => m.id === modelBId);
  const hasAdvancedChanges = thresholdOffset !== 0 || useTta;

  const handleFiles = (list: FileList | null) => {
    const first = list?.[0];
    if (first) {
      onSelectFile(first);
    }
  };

  return (
    <section className="rack-panel" aria-label="Chọn bản nhạc và cấu hình nhận diện">
      <div className="input-grid">
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          role="button"
          tabIndex={0}
          aria-label="Tải tệp nhạc từ máy lên để nhận diện"
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".wav,.mp3,.m4a,.ogg,.flac"
            hidden
            onChange={(e) => handleFiles(e.target.files)}
          />
          <div className="dropzone-top">
            <div className="dropzone-icon" aria-hidden="true">
              <UploadCloud size={18} />
            </div>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 700, fontSize: 13.5 }}>
                {uploadedFile ? uploadedFile.name : "Tải tệp nhạc từ máy"}
              </div>
              <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                {ffmpegAvailable
                  ? "Kéo thả hoặc chọn tệp WAV, MP3, M4A, OGG, FLAC (tối đa 30 MB)"
                  : "Kéo thả hoặc chọn tệp WAV (tối đa 30 MB)"}
              </div>
            </div>
          </div>
        </div>

        <div className="sample-deck">
          <div className="field-label">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <Disc3 size={14} /> Hoặc thử nhanh với bài mẫu
            </span>
            {samples.length > 6 && (
              <button
                type="button"
                className="link-btn"
                onClick={() => setShowAllSamples((v) => !v)}
              >
                {showAllSamples ? "Thu gọn" : `Xem tất cả (${samples.length})`}
              </button>
            )}
          </div>
          <div className="sample-chips">
            {visibleSamples.map((s) => (
              <button
                key={s.id}
                type="button"
                className="chip-btn"
                aria-pressed={selectedSampleId === s.id && uploadedFile === null}
                onClick={() => onSelectSample(s.id)}
              >
                {s.display_label}
              </button>
            ))}
          </div>
        </div>

        <div className="analyze-box">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="field-group">
              <label className="field-label" htmlFor="model-a-select">
                <span>{mode === "compare" ? "Mô hình A" : "Chọn mô hình"}</span>
              </label>
              <select
                id="model-a-select"
                className="select-ctrl"
                value={models.length === 0 ? "" : modelAId}
                disabled={models.length === 0}
                onChange={(e) => onModelAChange(e.target.value)}
              >
                {models.length === 0 ? (
                  <option value="">Chưa có mô hình (thiếu file trọng số)</option>
                ) : (
                  models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))
                )}
              </select>
              {selectedModelA?.metrics_badge && (
                <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                  {selectedModelA.metrics_badge}
                </div>
              )}
            </div>

            {mode === "compare" && (
              <div className="field-group">
                <label className="field-label" htmlFor="model-b-select">
                  <span>Mô hình B</span>
                </label>
                <select
                  id="model-b-select"
                  className="select-ctrl"
                  value={models.length === 0 ? "" : modelBId}
                  disabled={models.length === 0}
                  onChange={(e) => onModelBChange(e.target.value)}
                >
                  {models.length === 0 ? (
                    <option value="">Chưa có mô hình (thiếu file trọng số)</option>
                  ) : (
                    models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name}
                      </option>
                    ))
                  )}
                </select>
                {selectedModelB?.metrics_badge && (
                  <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                    {selectedModelB.metrics_badge}
                  </div>
                )}
              </div>
            )}

            <details className="adv-details">
              <summary className="adv-summary">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <SlidersHorizontal size={12} /> Tùy chỉnh nâng cao
                </span>
                <span className="adv-summary-right">
                  {hasAdvancedChanges && <span className="adv-badge">Đã chỉnh</span>}
                  <ChevronDown size={14} className="adv-chevron" aria-hidden="true" />
                </span>
              </summary>
              <div className="adv-body">
                <div className="field-group">
                  <label className="field-label" htmlFor="thr-offset-range">
                    <span>Độ nhạy nhận diện</span>
                    <span style={{ color: "var(--accent-amber)" }}>
                      {formatSensitivityLabel(thresholdOffset)}
                    </span>
                  </label>
                  <input
                    id="thr-offset-range"
                    className="range-input"
                    type="range"
                    min={-0.2}
                    max={0.2}
                    step={0.05}
                    value={thresholdOffset}
                    onChange={(e) => onThresholdOffsetChange(parseFloat(e.target.value))}
                  />
                </div>

                <label className="toggle-row">
                  <span>Phân tích kỹ hơn (chậm hơn chút)</span>
                  <input
                    type="checkbox"
                    checked={useTta}
                    onChange={(e) => onUseTtaChange(e.target.checked)}
                  />
                </label>
              </div>
            </details>
          </div>

          <button
            type="button"
            className="btn btn-primary"
            disabled={isSubmitting || models.length === 0 || (!selectedSampleId && !uploadedFile)}
            onClick={onAnalyze}
          >
            <Play size={15} />
            {isSubmitting
              ? "Đang nghe và nhận diện…"
              : mode === "compare"
                ? "So sánh 2 mô hình"
                : "Nhận diện nhạc cụ"}
          </button>
        </div>
      </div>
    </section>
  );
}
