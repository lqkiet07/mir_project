"""Grounded Vietnamese musicology synthesis (Gemini REST API with deterministic offline fallback)."""

import json
import re
from typing import Sequence

import httpx

from .config import GEMINI_TIMEOUT_S
from .schemas import ExplanationResult, InstrumentKnowledge, InstrumentScore

GEMINI_ENDPOINT_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")


_TRADITIONAL_EAST_ASIAN = frozenset({"dan_bau", "dan_nhi", "dan_tranh", "dan_ty_ba", "sao_truc"})


def build_offline_explanation(
    detected: Sequence[InstrumentScore],
    kb_map: dict[str, InstrumentKnowledge],
    mode: str = "offline",
    note: str = "",
) -> ExplanationResult:
    """Synthesize a concise, non-repetitive Vietnamese overview from verified knowledge rows."""
    if not detected:
        return ExplanationResult(
            mode=mode,
            summary_text=(
                "Chưa phát hiện rõ nhạc cụ nào ở mức độ nhạy hiện tại. "
                "Bạn có thể mở Tùy chỉnh nâng cao để tăng độ nhạy hoặc thử một đoạn nhạc hòa tấu khác."
            ),
            note=note,
        )

    cards = [kb_map[d.instrument] for d in detected if d.instrument in kb_map]
    names = [f"{d.display_name} ({round(d.max_prob * 100)}%)" for d in detected]
    slugs = {d.instrument for d in detected}
    has_east = bool(slugs & _TRADITIONAL_EAST_ASIAN)
    has_west = bool(slugs - _TRADITIONAL_EAST_ASIAN)
    has_proxy = any(c.is_proxy for c in cards)

    if len(detected) == 1:
        ensemble_desc = "Đây là đoạn độc tấu nổi bật với sắc thái riêng biệt của một nhạc cụ."
    elif has_east and has_west:
        ensemble_desc = (
            "Đây là bản hòa tấu giao thoa giữa nhạc cụ truyền thống Á Đông và nhạc cụ phương Tây, "
            "tạo nên màu sắc đối thoại âm sắc rõ nét."
        )
    elif has_east:
        ensemble_desc = "Bản thu mang đậm âm hưởng dân tộc truyền thống với các nhạc cụ Á Đông hòa quyện."
    else:
        ensemble_desc = "Đây là phần hòa âm của các nhạc cụ phương Tây với cấu trúc hòa tấu hài hòa."

    lines = [
        f"Bản thu có sự góp mặt nổi bật của **{len(detected)} nhạc cụ**: {', '.join(names)}. {ensemble_desc}",
    ]
    if has_proxy:
        lines.extend([
            "",
            "*Ghi chú dữ liệu:* Các nhạc cụ truyền thống Á Đông như đàn nhị, đàn tranh, tỳ bà và sáo trúc được "
            "nhận diện qua âm sắc tương đồng trong bộ ChMusic; riêng Đàn bầu dùng bản thu Việt Nam gốc.",
        ])
    return ExplanationResult(mode=mode, summary_text="\n".join(lines), note=note)


def _build_grounded_prompt(
    detected: Sequence[InstrumentScore], kb_map: dict[str, InstrumentKnowledge]
) -> str:
    facts = []
    for item in detected:
        kb = kb_map.get(item.instrument)
        if kb is None:
            continue
        facts.append({
            "ten_nhac_cu": kb.display_name,
            "ti_le_xuat_hien": f"{round(item.active_ratio * 100)}%",
            "do_tin_cay_cao_nhat": f"{round(item.max_prob * 100, 1)}%",
            "nguon_goc": kb.geo_origin,
            "phan_loai": kb.hs_family,
            "the_loai": kb.genre,
            "tac_pham_tieu_bieu": kb.famous_works,
            "luu_y_proxy": kb.proxy_note,
        })
    return (
        "Bạn là trợ lý âm nhạc học trong ứng dụng nhận diện nhạc cụ CT227H.\n"
        "Hãy viết một đoạn thuyết minh ngắn gọn (4-6 câu, tiếng Việt tự nhiên, không bịa đặt bất kỳ dữ kiện nào) "
        "về sự kết hợp các nhạc cụ được phát hiện dưới đây, chỉ sử dụng thông tin trong khối JSON sự thật.\n"
        "Nếu có trường luu_y_proxy khác rỗng, hãy nhắc ngắn gọn rằng âm sắc được đối chiếu qua nhạc cụ tương đồng ChMusic.\n\n"
        f"SU_THAT_DA_KIEM_CHUNG:\n{json.dumps(facts, ensure_ascii=False, indent=2)}"
    )


def generate_explanation(
    detected: Sequence[InstrumentScore],
    kb_map: dict[str, InstrumentKnowledge],
    api_key: str | None = None,
    model_name: str = "gemini-2.0-flash",
) -> ExplanationResult:
    """Generate grounded LLM narration via Gemini REST API, falling back safely to offline KB mode."""
    clean_key = (api_key or "").strip()
    if not detected:
        return build_offline_explanation(detected, kb_map, mode="offline")
    if not clean_key:
        return build_offline_explanation(
            detected,
            kb_map,
            mode="offline",
            note="",
        )

    safe_model = model_name.strip() if _SAFE_MODEL_RE.match(model_name.strip()) else "gemini-2.0-flash"
    url = GEMINI_ENDPOINT_TMPL.format(model=safe_model)
    payload = {
        "contents": [{"parts": [{"text": _build_grounded_prompt(detected, kb_map)}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 420},
    }
    try:
        resp = httpx.post(
            url,
            headers={"x-goog-api-key": clean_key, "Content-Type": "application/json"},
            json=payload,
            timeout=GEMINI_TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        if not text:
            raise ValueError("Empty response text from Gemini")
        return ExplanationResult(mode="gemini", model_used=safe_model, summary_text=text)
    except Exception:
        # Never forward raw HTTP exceptions or headers because x-goog-api-key must never leak.
        return build_offline_explanation(
            detected,
            kb_map,
            mode="offline_fallback",
            note="Trợ lý AI tạm thời không phản hồi — đang hiển thị bản tóm tắt sẵn có.",
        )
