"""
engine/ocr.py
=============
OCR helpers built on Tesseract via pytesseract.

Provides page-level text extraction with image pre-processing tuned for
scanned tax documents (high contrast, sharpening).

The module also exposes the routing function extract_text_from_page()
which returns native PDF text when available and falls back to OCR only
when the native text layer is empty or suspiciously short (< 50 chars).
"""

import io

import fitz
import pytesseract
from PIL import Image, ImageFilter, ImageEnhance


# Minimum native-text length before we conclude the page is scanned.
_NATIVE_TEXT_THRESHOLD = 50


def preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """
    Prepare a PIL image for Tesseract.

    Steps:
      1. Convert to grayscale — reduces noise from colour artefacts.
      2. Boost contrast (2×) — improves recognition of faint ink.
      3. Sharpen — helps with slightly out-of-focus scans.
    """
    img = img.convert("L")
    img = ImageEnhance.Contrast(img).enhance(2.0)
    return img.filter(ImageFilter.SHARPEN)


def ocr_page(page: fitz.Page, dpi: int = 300) -> str:
    """
    Rasterize a PDF page and run Tesseract OCR on it.

    Returns the extracted plain text string.
    """
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(
        preprocess_for_ocr(img),
        config="--psm 3",
    )


def extract_text_from_page(page: fitz.Page) -> tuple[str, bool]:
    """
    Return (text, used_ocr).

    Attempts to read native text from the page first.  Falls back to
    Tesseract OCR when the native layer is absent or too short to be
    meaningful (likely a scanned page stored as an image).
    """
    native = page.get_text("text").strip()
    if len(native) > _NATIVE_TEXT_THRESHOLD:
        return native, False
    return ocr_page(page), True
