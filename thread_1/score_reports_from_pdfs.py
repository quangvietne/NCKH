"""Chấm điểm A1 (Phần 2.2) cho Báo cáo Công ty dạng PDF → xuất CSV aggregate để dùng cho Phần 2.3.

Bạn hỏi: "điền đường dẫn input (file pdf) vào chỗ nào?"
→ Bạn điền bằng tham số `--pdf-dir` (thư mục chứa PDF) hoặc `--pdf` (1 file PDF).

Script này sẽ:
- Đọc PDF (ưu tiên PyMuPDF), trích xuất text
- Tiền xử lý/tokenize (giống logic trong comparative_scoring_a1.ipynb)
- Match từ điển A1 trong ESG_Dictionary/ESG.xlsx (term, weight -3..+3)
- Tính Total Score + Comparative Score = TotalScore / TokenCount
- Xuất:
  - outputs/comparative_scores/a1_report_scores_<YEAR>_<timestamp>_items.csv
  - outputs/comparative_scores/a1_report_scores_<YEAR>_<timestamp>_bank_agg.csv

Sau đó bạn dùng Phần 2.3:
  python consistency_assessment_pearson.py --report <..._bank_agg.csv>

Cài dependency (khuyến nghị):
  pip install pymupdf

Run ví dụ:
  python score_reports_from_pdfs.py --pdf-dir ESG_reporting --year 2023 --bank-from filename

Mapping bank chính xác nhất:
- Nếu tên file không rõ bank, hãy dùng `--mapping mapping.csv` với cột: pdf_path,bank
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import regex as reg
from underthesea import word_tokenize


PROJECT_ROOT = Path(__file__).resolve().parents[1]


A1_DICT_DEFAULT = PROJECT_ROOT / "ESG_Dictionary" / "ESG.xlsx"

PUNCT_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "’": "'",
        "‘": "'",
        "‚": "'",
        "‛": "'",
        "…": "...",
        "–": "-",
        "—": "-",
        "−": "-",
        "•": " ",
        "·": " ",
    }
)

MINIMAL_VI_STOPWORDS = {
    "và",
    "là",
    "của",
    "cho",
    "trong",
    "với",
    "để",
    "từ",
    "một",
    "các",
    "những",
    "này",
    "đó",
    "được",
    "bị",
    "khi",
    "đang",
    "đã",
    "sẽ",
    "cũng",
    "như",
    "về",
    "theo",
    "tại",
    "trên",
    "dưới",
    "ra",
    "vào",
}


def normalize_unicode_and_case(text: str) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = text.casefold()
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_punctuation(text: str) -> str:
    if not text:
        return ""
    text = text.translate(PUNCT_TRANSLATION)
    text = reg.sub(r"[\p{C}&&[^\t\n\r]]+", " ", text)
    text = re.sub(r"([!?.,])\1{1,}", r"\1", text)
    text = reg.sub(r"[\p{P}\p{S}]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_vi(text: str) -> List[str]:
    if not text:
        return []
    # underthesea trả string khi format="text"; ta lấy list token bằng split
    tok = word_tokenize(text, format="text")
    tokens = [t for t in tok.split() if t]
    return tokens


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    out: List[str] = []
    for t in tokens:
        if t in MINIMAL_VI_STOPWORDS:
            continue
        out.append(t)
    return out


def preprocess_to_tokens(text: str) -> List[str]:
    text = normalize_unicode_and_case(text)
    text = normalize_punctuation(text)
    tokens = tokenize_vi(text)
    tokens = [t.strip() for t in tokens if t.strip()]
    tokens = remove_stopwords(tokens)
    return tokens


def read_pdf_text(pdf_path: Path) -> str:
    """Extract text from PDF. Prefers PyMuPDF, falls back to pypdf."""
    # PyMuPDF
    try:
        import fitz  # type: ignore

        doc = fitz.open(pdf_path)
        parts: List[str] = []
        for page in doc:
            parts.append(page.get_text("text"))
        doc.close()
        return "\n".join(parts)
    except Exception:
        pass

    # pypdf fallback
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts)
    except Exception as e:
        raise RuntimeError(
            f"Cannot read PDF {pdf_path}. Install pymupdf (recommended): pip install pymupdf. Error: {e}"
        )


def load_a1_map(excel_path: Path) -> Tuple[Dict[Tuple[str, ...], float], int]:
    df = pd.read_excel(excel_path)
    if df.shape[1] < 2:
        raise ValueError(f"A1 excel must have >= 2 columns (term, weight). Got columns: {list(df.columns)}")

    term_col = df.columns[0]
    weight_col = df.columns[1]

    a1_map: Dict[Tuple[str, ...], float] = {}
    max_len = 1

    for _, row in df.iterrows():
        term = row.get(term_col)
        w = row.get(weight_col)
        if pd.isna(term) or pd.isna(w):
            continue

        try:
            weight = float(w)
        except Exception:
            continue

        term_tokens = preprocess_to_tokens(str(term))
        if not term_tokens:
            continue

        key = tuple(term_tokens)
        # nếu trùng key, giữ weight có trị tuyệt đối lớn hơn (an toàn hơn)
        if key in a1_map:
            if abs(weight) > abs(a1_map[key]):
                a1_map[key] = weight
        else:
            a1_map[key] = weight

        max_len = max(max_len, len(key))

    if not a1_map:
        raise ValueError(f"A1 map is empty after loading {excel_path}")

    return a1_map, max_len


@dataclass
class ScoringResult:
    total_score: float
    token_count: int
    comparative_score: float
    n_matches: int


def score_tokens(tokens: List[str], a1_map: Dict[Tuple[str, ...], float], max_term_len: int) -> ScoringResult:
    if not tokens:
        return ScoringResult(total_score=0.0, token_count=0, comparative_score=0.0, n_matches=0)

    total = 0.0
    matches = 0

    i = 0
    n = len(tokens)

    while i < n:
        hit = False
        max_j = min(n, i + max_term_len)
        # greedy longest-match
        for j in range(max_j, i, -1):
            key = tuple(tokens[i:j])
            if key in a1_map:
                total += a1_map[key]
                matches += 1
                i = j
                hit = True
                break
        if not hit:
            i += 1

    comp = total / n if n else 0.0
    return ScoringResult(total_score=float(total), token_count=int(n), comparative_score=float(comp), n_matches=int(matches))


def infer_bank_from_filename(pdf_path: Path) -> str:
    # heuristic: map alias trong filename → bank canonical
    s = normalize_unicode_and_case(f"{pdf_path.stem} {pdf_path.name}")
    s = re.sub(r"[^\w\s-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Add/adjust aliases as needed
    alias_to_bank = {
        "bidv": "BIDV",
        "vietcombank": "VIETCOMBANK",
        "vcb": "VIETCOMBANK",
        "vietinbank": "VIETINBANK",
        "ctg": "VIETINBANK",
        "agribank": "AGRIBANK",
        "tpbank": "TPBANK",
        "acb": "ACB",
        "techcombank": "TECHCOMBANK",
        "tcb": "TECHCOMBANK",
        "mb": "MB",
        "mbbank": "MB",
        "sacombank": "SACOMBANK",
        "stb": "SACOMBANK",
    }

    for alias, bank in alias_to_bank.items():
        if re.search(rf"\b{re.escape(alias)}\b", s):
            return bank
        # also allow substring match for cases like BIDV_2023_ESG
        if alias in s:
            return bank

    return s.upper() if s else "UNKNOWN"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score A1 comparative scores from PDF reports")
    p.add_argument("--pdf", type=str, default=None, help="Path to a single PDF")
    p.add_argument("--pdf-dir", type=str, default=None, help="Directory containing PDFs (recursive)")
    p.add_argument("--mapping", type=str, default=None, help="Optional CSV with columns: pdf_path,bank")
    p.add_argument(
        "--bank-from",
        type=str,
        default="filename",
        choices=["filename", "mapping"],
        help="How to assign bank/company label",
    )
    p.add_argument("--a1", type=str, default=str(A1_DICT_DEFAULT), help="Path to ESG.xlsx (A1 term/weight)")
    p.add_argument("--year", type=str, default="2023", help="Year label for outputs")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    def _resolve_input_path(p: str) -> Path:
        path = Path(p)
        if path.is_absolute():
            return path

        # 1) Interpret relative to current working directory
        cwd_candidate = (Path.cwd() / path)
        if cwd_candidate.exists():
            return cwd_candidate

        # 2) Fallback: interpret relative to PROJECT_ROOT
        root_candidate = (PROJECT_ROOT / path)
        return root_candidate

    pdfs: List[Path] = []
    if args.pdf:
        pdfs = [_resolve_input_path(args.pdf)]
    elif args.pdf_dir:
        root = _resolve_input_path(args.pdf_dir)
        pdfs = [p for p in root.rglob("*.pdf") if p.is_file()]
    else:
        raise ValueError("Provide either --pdf or --pdf-dir")

    pdfs = [p for p in pdfs if p.exists()]
    if not pdfs:
        raise FileNotFoundError("No PDF files found.")

    mapping: Optional[pd.DataFrame] = None
    if args.mapping:
        mapping_path = _resolve_input_path(args.mapping)
        mapping = pd.read_csv(mapping_path)
        if "pdf_path" not in mapping.columns or "bank" not in mapping.columns:
            raise ValueError("Mapping CSV must have columns: pdf_path,bank")
        # normalize paths for matching
        mapping["pdf_path_norm"] = mapping["pdf_path"].astype(str).apply(lambda s: str(Path(s)).lower())

    a1_path = _resolve_input_path(args.a1)
    if not a1_path.exists():
        raise FileNotFoundError(f"A1 dictionary not found: {a1_path}")

    a1_map, max_len = load_a1_map(a1_path)

    rows: List[Dict[str, Any]] = []
    for pdf_path in pdfs:
        bank = "UNKNOWN"
        if args.bank_from == "mapping":
            if mapping is None:
                raise ValueError("--bank-from mapping requires --mapping")
            key = str(pdf_path).lower()
            hit = mapping.loc[mapping["pdf_path_norm"] == key]
            if not hit.empty:
                bank = str(hit.iloc[0]["bank"]).strip()
            else:
                bank = infer_bank_from_filename(pdf_path)
        else:
            bank = infer_bank_from_filename(pdf_path)

        text = read_pdf_text(pdf_path)
        tokens = preprocess_to_tokens(text)
        res = score_tokens(tokens, a1_map, max_len)

        rows.append(
            {
                "year": str(args.year),
                "bank": bank,
                "pdf_path": str(pdf_path),
                "total_score": res.total_score,
                "token_count": res.token_count,
                "comparative_score": res.comparative_score,
                "n_matches": res.n_matches,
            }
        )

    df_items = pd.DataFrame(rows)

    # Aggregate giống schema *_bank_agg.csv của news
    agg = (
        df_items.groupby(["year", "bank"], dropna=False)
        .agg(
            n_items=("pdf_path", "count"),
            mean_total_score=("total_score", "mean"),
            mean_token_count=("token_count", "mean"),
            mean_comparative_score=("comparative_score", "mean"),
            weighted_comparative_score=("total_score", "sum"),
        )
        .reset_index()
    )

    # Convert weighted_comparative_score to token-weighted avg
    token_sum = df_items.groupby(["year", "bank"]) ["token_count"].sum().reset_index(name="token_sum")
    agg = agg.merge(token_sum, on=["year", "bank"], how="left")
    agg["weighted_comparative_score"] = agg.apply(
        lambda r: (r["weighted_comparative_score"] / r["token_sum"]) if r.get("token_sum") else 0.0,
        axis=1,
    )
    agg = agg.drop(columns=["token_sum"])

    out_dir = PROJECT_ROOT / "outputs" / "comparative_scores"
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_items = out_dir / f"a1_report_scores_{args.year}_{ts}_items.csv"
    out_agg = out_dir / f"a1_report_scores_{args.year}_{ts}_bank_agg.csv"

    df_items.to_csv(out_items, index=False, encoding="utf-8-sig")
    agg.to_csv(out_agg, index=False, encoding="utf-8-sig")

    print(f"PDFs scored: {len(pdfs)}")
    print(f"Saved items: {out_items}")
    print(f"Saved agg:   {out_agg}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
