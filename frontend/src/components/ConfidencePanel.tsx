import { useState } from "react";
import { BarChart3 } from "lucide-react";
import type { InstrumentScore, ModelInfo } from "../types/api";

interface ConfidencePanelProps {
  mode: "single" | "compare";
  modelA: ModelInfo;
  scoresA: InstrumentScore[];
  modelB?: ModelInfo;
  scoresB?: InstrumentScore[];
}

export function ConfidencePanel({
  mode,
  modelA,
  scoresA,
  modelB,
  scoresB,
}: ConfidencePanelProps) {
  const [showAll, setShowAll] = useState(false);
  const bMap = new Map((scoresB ?? []).map((s) => [s.instrument, s]));

  const highlightedCount = scoresA.filter(
    (s) => s.detected || (mode === "compare" && Boolean(bMap.get(s.instrument)?.detected))
  ).length;
  const defaultLimit = Math.max(highlightedCount, 5);
  const canToggle = scoresA.length > defaultLimit;
  const visibleScores = showAll || !canToggle ? scoresA : scoresA.slice(0, defaultLimit);

  return (
    <section className="rack-panel" aria-label="Mức độ nhận diện 12 nhạc cụ">
      <div className="rack-header">
        <div>
          <h2 className="rack-title">
            <BarChart3 size={16} color="var(--accent-amber)" />
            Mức độ nhận diện nhạc cụ
          </h2>
          {mode === "compare" && modelB ? (
            <div className="rack-subtitle legend-row">
              <span className="legend-item">
                <span className="swatch-dot" style={{ backgroundColor: "var(--accent-amber)" }} />
                <span>Thanh trên: {modelA.short_label}</span>
              </span>
              <span className="legend-item">
                <span className="swatch-dot" style={{ backgroundColor: "var(--accent-cyan)" }} />
                <span>Thanh dưới: {modelB.short_label}</span>
              </span>
            </div>
          ) : (
            <p className="rack-subtitle">
              Vạch trắng là mức chuẩn để xác nhận nhạc cụ có mặt trong bài
            </p>
          )}
        </div>
      </div>

      <div className="conf-list">
        {visibleScores.map((item) => {
          const pctA = Math.round(item.max_prob * 100);
          const thrPct = Math.round(item.threshold * 100);
          const itemB = bMap.get(item.instrument);
          const pctB = itemB ? Math.round(itemB.max_prob * 100) : 0;
          const delta = pctA - pctB;

          return (
            <div key={item.instrument} className={`conf-row ${mode === "compare" ? "compare" : ""}`}>
              <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0 }}>
                <span className="swatch-dot" style={{ backgroundColor: item.color }} />
                <span
                  style={{
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                    fontWeight: item.detected ? 700 : 400,
                    color: item.detected ? "var(--text-primary)" : "var(--text-muted)",
                  }}
                >
                  {item.display_name}
                </span>
              </div>

              {mode === "compare" && itemB ? (
                <div className="dual-bar-wrap">
                  <div className="bar-track mini">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${pctA}%`,
                        backgroundColor: item.detected ? "var(--accent-amber)" : "#475569",
                      }}
                    />
                  </div>
                  <div className="bar-track mini">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${pctB}%`,
                        backgroundColor: itemB.detected ? "var(--accent-cyan)" : "#334155",
                      }}
                    />
                  </div>
                </div>
              ) : (
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${pctA}%`,
                      backgroundColor: item.detected ? item.color : "#3b475c",
                    }}
                  />
                  <div className="bar-thr" style={{ left: `${thrPct}%` }} title={`Mức chuẩn xác nhận: ${thrPct}%`} />
                </div>
              )}

              {mode === "compare" && itemB ? (
                <div className="mono-num" style={{ textAlign: "right", fontSize: 12 }}>
                  <span>{pctA}%</span>
                  <span style={{ color: "var(--text-muted)" }}> / {pctB}% </span>
                  <span
                    style={{
                      color: delta === 0 ? "var(--text-muted)" : delta > 0 ? "#34d399" : "#f43f5e",
                    }}
                  >
                    ({delta === 0 ? "=" : delta > 0 ? `+${delta}` : delta})
                  </span>
                </div>
              ) : (
                <div
                  className="mono-num"
                  style={{
                    textAlign: "right",
                    fontWeight: item.detected ? 700 : 400,
                    color: item.detected ? "var(--text-primary)" : "var(--text-muted)",
                  }}
                >
                  {pctA}%
                </div>
              )}
            </div>
          );
        })}
      </div>

      {canToggle && (
        <button
          type="button"
          className="expand-list-btn"
          onClick={() => setShowAll((v) => !v)}
        >
          {showAll ? "Thu gọn danh sách" : `Xem tất cả ${scoresA.length} nhạc cụ`}
        </button>
      )}
    </section>
  );
}
