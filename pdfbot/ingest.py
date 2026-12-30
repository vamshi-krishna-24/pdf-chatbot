"""PDF ingestion: extract text from typed PDFs, OCR for scanned PDFs.

Mirrors the 2023 internship pipeline: two code paths depending on whether the
PDF has an embedded text layer.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

OCR_DPI = 200


@dataclass
class PageText:
    page_number: int  # 1-based
    text: str
    source: str  # "text-layer" | "ocr"


@dataclass
class Document:
    path: str
    pages: list[PageText] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


def _has_text_layer(page: fitz.Page, min_chars: int = 20) -> bool:
    text = page.get_text("text").strip()
    return len(text) >= min_chars


def _ocr_page(page: fitz.Page) -> str:
    """Render page to pixmap and run OCR."""
    from rapidocr_onnxruntime import RapidOCR

    if not hasattr(_ocr_page, "_engine"):
        _ocr_page._engine = RapidOCR()
    pix = page.get_pixmap(dpi=OCR_DPI)
    img_bytes = pix.tobytes("png")
    import io

    import numpy as np
    from PIL import Image

    img = Image.open(io.BytesIO(img_bytes))
    result, _ = _ocr_page._engine(np.asarray(img))
    if not result:
        return ""
    # result: list of [box, text, score]
    lines = [r[1] for r in result]
    return "\n".join(lines)


def ingest_pdf(path: str | Path) -> Document:
    path = Path(path)
    doc = Document(path=str(path))
    pdf = fitz.open(path)
    try:
        for i, page in enumerate(pdf):
            if _has_text_layer(page):
                doc.pages.append(
                    PageText(page_number=i + 1, text=page.get_text("text").strip(), source="text-layer")
                )
            else:
                doc.pages.append(
                    PageText(page_number=i + 1, text=_ocr_page(page).strip(), source="ocr")
                )
    finally:
        pdf.close()
    return doc


def ingest_directory(dirpath: str | Path) -> list[Document]:
    docs = []
    for p in sorted(Path(dirpath).glob("*.pdf")):
        print(f"  ingesting {p.name} ...")
        docs.append(ingest_pdf(p))
    return docs
