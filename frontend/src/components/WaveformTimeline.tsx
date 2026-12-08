import { useEffect, useRef, useState } from "react";
import { Pause, Play, Volume2 } from "lucide-react";
import type { InstrumentScore, TimelinePoint } from "../types/api";

interface WaveformTimelineProps {
  audioUrl: string | null;
  sourceName: string;
  durationS: number;
  peaks: number[];
  detected: InstrumentScore[];
  allScores: InstrumentScore[];
  timeline: TimelinePoint[];
  supportsTimeline: boolean;
}

function formatClock(sec: number, subSecond = false): string {
  const safe = Math.max(0, sec);
  if (subSecond) {
    return `${safe.toFixed(1)}s`;
  }
  const s = Math.floor(safe);
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, "0")}`;
}

export function WaveformTimeline({
  audioUrl,
  sourceName,
  durationS,
  peaks,
  detected,
  allScores,
  timeline,
  supportsTimeline,
}: WaveformTimelineProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [mediaDuration, setMediaDuration] = useState(durationS);

  const effectiveDur = mediaDuration > 0 ? mediaDuration : durationS || 1;
  const playheadPct = Math.min(100, Math.max(0, (currentTime / effectiveDur) * 100));

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setMediaDuration(durationS);
  }, [audioUrl, durationS]);

  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const tick = () => {
      const el = audioRef.current;
      if (el) {
        setCurrentTime(el.currentTime);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying]);

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play();
    } else {
      el.pause();
    }
  };

  const seekAtClientX = (clientX: number, rect: DOMRect) => {
    const el = audioRef.current;
    if (!el || rect.width <= 0) return;
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const targetSec = ratio * effectiveDur;
    el.currentTime = targetSec;
    setCurrentTime(targetSec);
  };

  const lanesToShow = detected.length > 0 ? detected : allScores.slice(0, 3);

  return (
    <section className="rack-panel" aria-label="Trình phát nhạc và thời điểm xuất hiện từng nhạc cụ">
      <div className="transport-bar">
        <button
          type="button"
          className="btn btn-primary"
          disabled={!audioUrl}
          onClick={togglePlay}
          aria-label={isPlaying ? "Tạm dừng âm thanh" : "Phát âm thanh"}
        >
          {isPlaying ? <Pause size={15} /> : <Play size={15} />}
          {isPlaying ? "Tạm dừng" : "Phát nhạc"}
        </button>

        <div className="mono-num" style={{ fontSize: 13 }}>
          {formatClock(currentTime)} / {formatClock(effectiveDur)}
        </div>

        <div className="transport-meta">
          <Volume2 size={14} style={{ flexShrink: 0 }} />
          <span className="transport-file">{sourceName}</span>
          <span className="transport-hint">Nhấp vào sóng âm để tua nhanh</span>
        </div>

        {audioUrl && (
          <audio
            ref={audioRef}
            src={audioUrl}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            onEnded={() => setIsPlaying(false)}
            onLoadedMetadata={(e) => {
              const d = e.currentTarget.duration;
              if (Number.isFinite(d) && d > 0) setMediaDuration(d);
            }}
          />
        )}
      </div>

      <div className="waveform-stage">
        <div className="track-grid">
          <div className="track-label">
            <span className="swatch-dot" style={{ backgroundColor: "var(--accent-cyan)" }} />
            <span className="name">Sóng âm</span>
          </div>

          <div
            className="waveform-canvas-wrap"
            role="slider"
            tabIndex={0}
            aria-label="Thanh tua sóng âm"
            aria-valuemin={0}
            aria-valuemax={effectiveDur}
            aria-valuenow={Math.round(currentTime * 10) / 10}
            onClick={(e) => seekAtClientX(e.clientX, e.currentTarget.getBoundingClientRect())}
            onKeyDown={(e) => {
              const el = audioRef.current;
              if (!el) return;
              if (e.key === "ArrowRight") {
                el.currentTime = Math.min(effectiveDur, el.currentTime + 1.5);
                setCurrentTime(el.currentTime);
              } else if (e.key === "ArrowLeft") {
                el.currentTime = Math.max(0, el.currentTime - 1.5);
                setCurrentTime(el.currentTime);
              }
            }}
          >
            <svg width="100%" height="100%" viewBox="0 0 240 80" preserveAspectRatio="none" aria-hidden="true">
              {peaks.map((amp, idx) => {
                const h = Math.max(4, amp * 68);
                const y = (80 - h) / 2;
                const played = ((idx + 0.5) / Math.max(1, peaks.length)) * 100 <= playheadPct;
                return (
                  <rect
                    key={idx}
                    x={idx + 0.15}
                    y={y}
                    width={0.7}
                    height={h}
                    rx={0.35}
                    fill={played ? "#38BDF8" : "#475569"}
                    opacity={played ? 0.95 : 0.72}
                  />
                );
              })}
            </svg>
            <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
          </div>
        </div>

        {!supportsTimeline || timeline.length === 0 ? (
          <div style={{ fontSize: 12.5, color: "var(--text-muted)", paddingLeft: 4 }}>
            Mô hình này chỉ nhận diện tổng thể cả bài. Hãy chọn Mô hình Tổng hợp hoặc CNN14 để xem thời điểm từng
            nhạc cụ vang lên.
          </div>
        ) : (
          lanesToShow.map((inst) => (
            <div key={inst.instrument} className="track-grid">
              <div className="track-label" title={`${inst.display_name} (${Math.round(inst.max_prob * 100)}%)`}>
                <span className="swatch-dot" style={{ backgroundColor: inst.color }} />
                <span className="name">{inst.display_name}</span>
              </div>

              <div
                className="lane-strip"
                onClick={(e) => seekAtClientX(e.clientX, e.currentTarget.getBoundingClientRect())}
              >
                {timeline.map((pt, idx) => {
                  const p = pt.probs[inst.instrument] ?? 0;
                  const active = p >= inst.threshold * 0.85;
                  const opacity = active ? Math.max(0.35, Math.min(1, p)) : Math.max(0.06, p * 0.25);
                  return (
                    <div
                      key={`${inst.instrument}-${idx}`}
                      className="lane-cell"
                      title={`${pt.time_s.toFixed(1)}s · ${inst.display_name}: ${Math.round(p * 100)}%`}
                      style={{ backgroundColor: inst.color, opacity }}
                    />
                  );
                })}
                <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
              </div>
            </div>
          ))
        )}

        <div className="track-grid">
          <div />
          <div className="axis-ticks mono-num">
            <span>{formatClock(0, effectiveDur < 10)}</span>
            <span>{formatClock(effectiveDur * 0.25, effectiveDur < 10)}</span>
            <span>{formatClock(effectiveDur * 0.5, effectiveDur < 10)}</span>
            <span>{formatClock(effectiveDur * 0.75, effectiveDur < 10)}</span>
            <span>{formatClock(effectiveDur, effectiveDur < 10)}</span>
          </div>
        </div>
      </div>
    </section>
  );
}
