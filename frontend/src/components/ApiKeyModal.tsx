import { useEffect, useState } from "react";
import { KeyRound, X } from "lucide-react";

interface ApiKeyModalProps {
  open: boolean;
  initialKey: string;
  onSave: (key: string) => void;
  onClose: () => void;
}

export function ApiKeyModal({ open, initialKey, onSave, onClose }: ApiKeyModalProps) {
  const [draft, setDraft] = useState(initialKey);

  useEffect(() => {
    setDraft(initialKey);
  }, [initialKey, open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="llm-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-card">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <h2 id="llm-modal-title" className="rack-title">
            <KeyRound size={16} color="var(--accent-amber)" />
            Cài đặt Trợ lý AI (Tùy chọn)
          </h2>
          <button type="button" className="btn" aria-label="Đóng hộp thoại" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <p style={{ margin: 0, fontSize: 13, color: "var(--text-muted)" }}>
          Nhập mã khóa Google Gemini nếu bạn muốn trợ lý viết lời giới thiệu sinh động hơn cho bản nhạc. Nếu bỏ
          trống, ứng dụng vẫn chạy đầy đủ bằng bản tóm tắt sẵn có mà không cần mạng. Mã khóa chỉ lưu tạm trong
          phiên trình duyệt này.
        </p>

        <div className="field-group">
          <label className="field-label" htmlFor="gemini-key-input">
            Mã khóa Gemini API
          </label>
          <input
            id="gemini-key-input"
            className="text-input mono-num"
            type="password"
            placeholder="Dán mã khóa bắt đầu bằng AIza..."
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            autoFocus
          />
        </div>

        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <button
            type="button"
            className="btn"
            onClick={() => {
              onSave("");
              onClose();
            }}
          >
            Dùng chế độ mặc định
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              onSave(draft.trim());
              onClose();
            }}
          >
            Lưu cài đặt
          </button>
        </div>
      </div>
    </div>
  );
}
