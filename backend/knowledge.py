"""Musicology knowledge base loader for 12 Vietnamese & Western instruments."""

import csv
from pathlib import Path

from .schemas import InstrumentKnowledge

DISPLAY_NAMES_VI: dict[str, str] = {
    "acoustic_guitar": "Guitar thùng",
    "cello": "Đàn Cello",
    "dan_bau": "Đàn bầu",
    "dan_nhi": "Đàn nhị (Nhị hồ)",
    "dan_tranh": "Đàn tranh (Cổ tranh)",
    "dan_ty_ba": "Đàn tỳ bà (Pipa)",
    "flute": "Sáo ngang (Flute)",
    "piano": "Đàn Piano",
    "sao_truc": "Sáo trúc (Địch tử)",
    "saxophone": "Kèn Saxophone",
    "trumpet": "Kèn Trumpet",
    "violin": "Đàn Violin",
}

SHORT_NAMES_VI: dict[str, str] = {
    "acoustic_guitar": "Guitar thùng",
    "cello": "Cello",
    "dan_bau": "Đàn bầu",
    "dan_nhi": "Đàn nhị",
    "dan_tranh": "Đàn tranh",
    "dan_ty_ba": "Đàn tỳ bà",
    "flute": "Sáo ngang",
    "piano": "Piano",
    "sao_truc": "Sáo trúc",
    "saxophone": "Saxophone",
    "trumpet": "Trumpet",
    "violin": "Violin",
}

TRACK_COLORS: dict[str, str] = {
    "dan_bau": "#F59E0B",
    "dan_tranh": "#FB923C",
    "dan_nhi": "#FBBF24",
    "dan_ty_ba": "#FCD34D",
    "sao_truc": "#34D399",
    "flute": "#2DD4BF",
    "saxophone": "#38BDF8",
    "trumpet": "#60A5FA",
    "violin": "#A78BFA",
    "cello": "#C084FC",
    "acoustic_guitar": "#F472B6",
    "piano": "#E2E8F0",
}

PROXY_NOTES: dict[str, str] = {
    "dan_nhi": "Âm sắc được đối chiếu qua Nhị hồ (Erhu) trong bộ dữ liệu ChMusic.",
    "dan_tranh": "Âm sắc được đối chiếu qua Cổ tranh (Guzheng) trong bộ dữ liệu ChMusic.",
    "dan_ty_ba": "Âm sắc được đối chiếu qua Tỳ bà (Pipa) trong bộ dữ liệu ChMusic.",
    "sao_truc": "Âm sắc được đối chiếu qua Địch tử (Dizi) trong bộ dữ liệu ChMusic.",
}


def load_knowledge_base(kb_path: Path) -> dict[str, InstrumentKnowledge]:
    """Parse knowledge_base.csv into structured Vietnamese + proxy-aware records."""
    if not kb_path.is_file():
        raise FileNotFoundError(f"Missing knowledge base file: {kb_path}")

    kb: dict[str, InstrumentKnowledge] = {}
    with kb_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            slug = row["instrument"].strip()
            proxy_note = PROXY_NOTES.get(slug, "")
            kb[slug] = InstrumentKnowledge(
                instrument=slug,
                display_name=DISPLAY_NAMES_VI.get(slug, slug),
                color=TRACK_COLORS.get(slug, "#94A3B8"),
                geo_origin=row["geo_origin"].strip(),
                hs_family=row["hs_family"].strip(),
                hs_detail=row["hs_detail"].strip(),
                source_corpus=row["source_corpus"].strip(),
                genre=row["genre"].strip(),
                famous_works=row["famous_works"].strip(),
                llm_description=row["llm_description"].strip(),
                is_proxy=bool(proxy_note),
                proxy_note=proxy_note,
            )
    return kb
