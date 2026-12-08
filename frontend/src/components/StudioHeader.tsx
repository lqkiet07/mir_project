import { AudioWaveform, GitCompareArrows, KeyRound, Sparkles } from "lucide-react";

interface StudioHeaderProps {
  mode: "single" | "compare";
  onModeChange: (mode: "single" | "compare") => void;
  hasGeminiKey: boolean;
  serverGeminiConfigured: boolean;
  onOpenSettings: () => void;
}

export function StudioHeader({
  mode,
  onModeChange,
  hasGeminiKey,
  serverGeminiConfigured,
  onOpenSettings,
}: StudioHeaderProps) {
  const llmActive = hasGeminiKey || serverGeminiConfigured;

  return (
    <header className="studio-header">
      <div className="studio-header-inner">
        <div className="brand-group">
          <div className="brand-mark" aria-hidden="true">
            <AudioWaveform size={20} strokeWidth={1.9} />
          </div>
          <h1 className="brand-title">Nhận diện 12 Nhạc cụ</h1>
        </div>

        <div className="header-controls">
          <div className="segmented" role="group" aria-label="Chế độ xem">
            <button
              type="button"
              aria-pressed={mode === "single"}
              onClick={() => onModeChange("single")}
            >
              <Sparkles size={14} />
              Nhận diện
            </button>
            <button
              type="button"
              aria-pressed={mode === "compare"}
              onClick={() => onModeChange("compare")}
            >
              <GitCompareArrows size={14} />
              So sánh mô hình
            </button>
          </div>

          <button
            type="button"
            className="btn"
            onClick={onOpenSettings}
            title={
              llmActive
                ? "Đang bật trợ lý Gemini AI — nhấp để thay đổi"
                : "Đang dùng tóm tắt sẵn có — nhấp để cài đặt Gemini AI"
            }
          >
            <span
              className="dot-indicator"
              style={{ backgroundColor: llmActive ? "var(--status-ok)" : "var(--accent-amber)" }}
              aria-hidden="true"
            />
            <KeyRound size={14} />
            Trợ lý AI
          </button>
        </div>
      </div>
    </header>
  );
}
