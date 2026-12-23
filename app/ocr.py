"""Turn an uploaded purchase-order photo into text.

v1 uses Tesseract (eng + tam when installed). Later this swaps in a fine-tuned
TrOCR model for handwritten Tamil, or Gemini vision, behind the same function.
"""
from __future__ import annotations

import io

import pytesseract
from PIL import Image, ImageOps


def available_langs() -> str:
    try:
        langs = set(pytesseract.get_languages(config=""))
    except pytesseract.TesseractNotFoundError:
        return "eng"
    return "+".join(l for l in ("eng", "tam") if l in langs) or "eng"


class OCRUnavailable(RuntimeError):
    pass


def image_to_text(data: bytes) -> str:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("L")
    # upscale small phone crops; Tesseract likes ~300 dpi text
    if img.width < 1500:
        scale = 1500 / img.width
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    try:
        return pytesseract.image_to_string(img, lang=available_langs()).strip()
    except pytesseract.TesseractNotFoundError as e:
        raise OCRUnavailable(
            "Tesseract OCR is not installed. Install it (Windows: github.com/UB-Mannheim/tesseract/wiki) "
            "and add it to PATH, then restart TexDesk."
        ) from e
