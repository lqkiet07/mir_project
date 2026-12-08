import { Fragment, type ReactNode } from "react";
import { BookOpen } from "lucide-react";
import type { ExplanationResult, InstrumentKnowledge } from "../types/api";

interface MusicologyPanelProps {
  explanation: ExplanationResult;
  cards: InstrumentKnowledge[];
}

function renderInlineEmphasis(line: string): ReactNode[] {
  // Parse simple **bold** and *italic* spans cleanly without dangerouslySetInnerHTML.
  const tokens = line.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
  return tokens.map((tok, i) => {
    if (tok.startsWith("**") && tok.endsWith("**") && tok.length > 4) {
      return <strong key={i}>{tok.slice(2, -2)}</strong>;
    }
    if (tok.startsWith("*") && tok.endsWith("*") && tok.length > 2) {
      return <em key={i}>{tok.slice(1, -1)}</em>;
    }
    return <Fragment key={i}>{tok}</Fragment>;
  });
}

function NarrationBody({ text }: { text: string }) {
  const lines = text.split("\n");
  return (
    <div className="narration-box">
      {lines.map((raw, idx) => {
        const trimmed = raw.trim();
        if (!trimmed) {
          return <div key={idx} style={{ height: 6 }} />;
        }
        return (
          <div key={idx} style={{ marginBottom: 3 }}>
            {renderInlineEmphasis(trimmed)}
          </div>
        );
      })}
    </div>
  );
}

const INSTRUMENT_GROUP_VI: Record<string, string> = {
  acoustic_guitar: "Nhạc cụ dây gảy",
  cello: "Nhạc cụ dây kéo (âm trầm)",
  dan_bau: "Nhạc cụ dây gảy (độc huyền)",
  dan_nhi: "Nhạc cụ dây kéo (2 dây)",
  dan_tranh: "Nhạc cụ dây gảy (nhiều dây)",
  dan_ty_ba: "Nhạc cụ dây gảy (4 dây)",
  flute: "Nhạc cụ hơi (sáo ngang)",
  piano: "Nhạc cụ phím gõ dây",
  sao_truc: "Nhạc cụ hơi (sáo trúc)",
  saxophone: "Nhạc cụ hơi (dăm đơn)",
  trumpet: "Nhạc cụ kèn đồng",
  violin: "Nhạc cụ dây kéo (âm cao)",
};

const PROXY_REF_VI: Record<string, string> = {
  dan_nhi: "Nhị hồ (Erhu)",
  dan_tranh: "Cổ tranh (Guzheng)",
  dan_ty_ba: "Tỳ bà (Pipa)",
  sao_truc: "Địch tử (Dizi)",
};

function formatFriendlyGenre(raw: string): string {
  // Strip corpus sample counts and training parenthetical notes for clean end-user reading.
  return raw
    .split(";")
    .map((part) => part.replace(/\([^)]*\)/g, "").trim())
    .filter(Boolean)
    .join(", ");
}

function formatFriendlyWorks(raw: string): string {
  // Clean English repertoire tags while keeping recognizable Vietnamese/classic work titles.
  return raw
    .split(";")
    .map((part) => part.replace(/\s*\([^)]*repertoire\)/gi, "").trim())
    .filter(Boolean)
    .join(", ");
}

export function MusicologyPanel({ explanation, cards }: MusicologyPanelProps) {
  const modeLabel = explanation.mode === "gemini" ? "Trợ lý AI" : "Tóm tắt sẵn có";

  return (
    <section className="rack-panel" aria-label="Giới thiệu bản nhạc và nhạc cụ">
      <div className="rack-header">
        <div>
          <h2 className="rack-title">
            <BookOpen size={16} color="var(--accent-cyan)" />
            Giới thiệu bản nhạc & nhạc cụ
          </h2>
          {explanation.note && <p className="rack-subtitle">{explanation.note}</p>}
        </div>
        <span className={`status-pill ${explanation.mode === "gemini" ? "ok" : "amber"}`}>
          {modeLabel}
        </span>
      </div>

      <NarrationBody text={explanation.summary_text} />

      {cards.length > 0 && (
        <div className="kb-grid">
          {cards.map((card) => (
            <article key={card.instrument} className="kb-card">
              <h3>
                <span className="swatch-dot" style={{ backgroundColor: card.color }} />
                {card.display_name}
              </h3>
              <p className="kb-meta">
                <strong>Nguồn gốc:</strong> {card.geo_origin}
              </p>
              <p className="kb-meta">
                <strong>Nhóm nhạc cụ:</strong> {INSTRUMENT_GROUP_VI[card.instrument] ?? card.hs_family}
              </p>
              <p className="kb-meta">
                <strong>Thể loại:</strong> {formatFriendlyGenre(card.genre)}
              </p>
              <p className="kb-meta">
                <strong>Tác phẩm tiêu biểu:</strong> {formatFriendlyWorks(card.famous_works)}
              </p>
              {card.is_proxy && (
                <p className="kb-meta">
                  <strong>Âm sắc tham chiếu:</strong> {PROXY_REF_VI[card.instrument] ?? card.proxy_note}
                </p>
              )}
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
