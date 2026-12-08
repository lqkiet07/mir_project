import { useEffect, useRef, useState } from "react";
import { KeyRound, X } from "lucide-react";

interface ApiKeyModalProps {
  open: boolean;
  initialKey: string;
  onSave: (key: string) => void;
  onClose: () => void;
}

export function ApiKeyModal({ open, initialKey, onSave, onClose }: ApiKeyModalProps) {
  const [draft, setDraft] = useState(initialKey);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);

  useEffect(() => {
    setDraft(initialKey);
  }, [initialKey, open]);

  useEffect(() => {
    if (open && !wasOpenRef.current) {
      // Save caller focus before moving focus into the input, otherwise React autoFocus overwrites activeElement first.
      const active = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      restoreFocusRef.current = active && active !== document.body ? active : null;
      inputRef.current?.focus();
    } else if (!open && wasOpenRef.current) {
      restoreFocusRef.current?.focus();
      restoreFocusRef.current = null;
    }
    wasOpenRef.current = open;
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
        return;
      }
      if (e.key !== "Tab" || !dialogRef.current) return;
      const focusables = Array.from(
        dialogRef.current.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
        )
      );
      if (focusables.length === 0) {
        e.preventDefault();
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (!first || !last) return;
      if (e.shiftKey && (document.activeElement === first || !dialogRef.current.contains(document.activeElement))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (document.activeElement === last || !dialogRef.current.contains(document.activeElement))) {
        e.preventDefault();
        first.focus();
      }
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
      <div ref={dialogRef} className="modal-card">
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
            ref={inputRef}
            id="gemini-key-input"
            className="text-input mono-num"
            type="password"
            placeholder="Dán mã khóa bắt đầu bằng AIza..."
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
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
