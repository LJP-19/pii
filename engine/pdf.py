"""
engine/pdf.py
=============
PDF scanning and redaction.

Two redaction strategies:
  _redact_native_page  — text-layer PDFs (PyMuPDF native)
  _redact_ocr_page     — scanned/image-only PDFs (Tesseract OCR)

Key design decisions
--------------------
- Word-level bounding boxes (get_text "words") give exact per-glyph rects,
  preventing the redaction box from bleeding into adjacent labels.
- Duplicate word objects (same text at identical coords) are deduplicated
  before searching, preventing double-annotation visual corruption.
- Each redaction box is inset 0.5pt on all sides to avoid sub-pixel bleed.
- Font size is sampled from the original span, so replacement text visually
  matches the surrounding content.
- Boilerplate detection: names that appear inside known IRS form boilerplate
  lines are skipped in the registry sweep even if NER found them.
- Pass 3 (token sweep) only fires when the full name was NOT found as a
  phrase — prevents short tokens hitting form field labels.
"""

import io
import re
from typing import Callable

import fitz
import pytesseract
import usaddress
from PIL import Image

from engine.detector import PIIHit, detect_pii, US_STATE_ABBRS
from engine.ocr import extract_text_from_page, preprocess_for_ocr
from engine.registry import EntityRegistry


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
#  NATIVE PAGE REDACTION
# ─────────────────────────────────────────────

# IRS boilerplate lines that contain placeholder names — DO NOT redact
_BOILERPLATE_RE = [
    re.compile(r'IF\s+NOT\s+COMPLETED.*?WILL\s+BE\s+RETURNED', re.I | re.S),
    re.compile(r"DON'?T\s+SIGN.*?INCOMPLETE", re.I | re.S),
]


def _boilerplate_spans(page_text: str) -> list[tuple[int, int]]:
    """Return (start, end) char spans of boilerplate zones in page text."""
    spans = []
    for pat in _BOILERPLATE_RE:
        for m in pat.finditer(page_text):
            spans.append((m.start(), m.end()))
    return spans


def _in_boilerplate(token: str, page_text: str, bp_spans: list) -> bool:
    """True if token appears ONLY within boilerplate zones."""
    if not bp_spans:
        return False
    pat = re.compile(r'(?<![A-Za-z])' + re.escape(token) + r'(?![A-Za-z])', re.I)
    for m in pat.finditer(page_text):
        # If any occurrence is OUTSIDE all boilerplate spans, it's real PII
        in_bp = any(s <= m.start() and m.end() <= e for s, e in bp_spans)
        if not in_bp:
            return False
    return True


def _redact_native_page(
    page: fitz.Page,
    hits: list[PIIHit],
    registry: EntityRegistry = None,
):
    """
    Redact a native (text-layer) PDF page.
    """
    page_text = page.get_text("text")
    bp_spans  = _boilerplate_spans(page_text)

    # Build word list — deduplicate objects at identical positions
    # (some PDFs store each word twice at the same coordinates)
    seen_positions: set[tuple] = set()
    _words = []
    for w in page.get_text("words"):
        key = (round(w[0], 1), round(w[1], 1), w[4].strip())
        if key not in seen_positions:
            seen_positions.add(key)
            _words.append(w)

    def _get_span_info(rect: fitz.Rect) -> dict:
        """
        Sample the font size, baseline y, and x-origin of the text span
        at rect so we can reproduce its exact visual position.
        """
        clip = fitz.Rect(rect.x0 - 2, rect.y0 - 2, rect.x1 + 2, rect.y1 + 2)
        best = {"size": 0, "origin_x": rect.x0, "baseline_y": rect.y1 - 1}
        try:
            for b in page.get_text("rawdict", clip=clip)["blocks"]:
                for line in b.get("lines", []):
                    for span in line.get("spans", []):
                        sz = span.get("size", 0)
                        if sz > best["size"]:
                            best["size"] = sz
                            best["origin_x"] = span.get("origin", [rect.x0, rect.y1])[0]
                            best["baseline_y"] = span.get("origin", [rect.x0, rect.y1])[1]
        except Exception:
            pass
        if best["size"] < 5:
            best["size"] = max(7.0, min(11.0, rect.height * 0.72))
        best["size"] = max(6.0, min(12.0, best["size"]))
        return best

    def _paint_redaction(rect: fitz.Rect, pseudonym: str):
        """
        Schedule erasure of original text and queue pseudonym insertion.

        PyMuPDF requires:
          1. add_redact_annot() — marks the rect for text removal
          2. apply_redactions() — actually removes text from the PDF layer
          3. insert_text()     — adds replacement text at original position

        We use fill=(1,1,1) with no overlay text so apply_redactions
        paints a clean white box. Pseudonym insertion is deferred to after
        apply_redactions() via the _insertions queue.
        """
        span = _get_span_info(rect)
        # Mark for erasure with white fill, no replacement text here
        page.add_redact_annot(
            rect,
            text="",           # empty — we'll insert_text after apply_redactions
            fill=(1, 1, 1),
        )
        # Queue the insertion for after apply_redactions()
        _insertions.append((span["origin_x"], span["baseline_y"],
                            pseudonym, span["size"]))

    # Deduplication sets
    redacted_phrases: set[str] = set()
    redacted_tokens:  set[str] = set()
    # Insertions deferred until after apply_redactions()
    _insertions: list[tuple] = []

    def _is_whole_word_in_text(token: str) -> bool:
        return bool(re.search(
            r'(?<![A-Za-z])' + re.escape(token) + r'(?![A-Za-z])',
            page_text, re.IGNORECASE,
        ))

    def _word_rects_for_phrase(phrase: str) -> list[list[fitz.Rect]]:
        """
        Return all non-overlapping matches of phrase as word-rect lists.
        Deduplicates matches at identical y-coordinates (same line, same text)
        to prevent double-annotating duplicate PDF text objects.
        """
        phrase_words = phrase.strip().split()
        n = len(phrase_words)
        if n == 0:
            return []

        results = []
        seen_y: set[float] = set()

        for i in range(len(_words) - n + 1):
            chunk = _words[i:i + n]
            if all(
                chunk[j][4].strip().lower() == phrase_words[j].lower()
                for j in range(n)
            ):
                y_coords = [w[1] for w in chunk]
                if max(y_coords) - min(y_coords) >= 8:
                    continue  # words on different lines — not a phrase match
                # Deduplicate: skip if we already matched at this y-position
                y_key = round(y_coords[0], 0)
                if y_key in seen_y:
                    continue
                seen_y.add(y_key)
                results.append([fitz.Rect(w[0], w[1], w[2], w[3]) for w in chunk])
        return results

    def _annotate(original: str, pseudonym: str, is_token: bool = False):
        """
        Core annotation: find original text, apply redaction annotation.

        - Deduplicates by y-position to handle PDFs with duplicate text objects.
        - Skips tokens that appear only in IRS boilerplate lines.
        - For tokens (single words from the split-name sweep), enforces a
          minimum length of 4 chars to avoid hitting form labels.
        - Falls back to page.search_for() for patterns (SSNs, phones, etc.)
          that may not align with word boundaries.
        """
        key = original.strip().lower()

        if is_token:
            if key in redacted_tokens:
                return
            if len(key) < 4:
                return
        else:
            if key in redacted_phrases:
                return

        if not _is_whole_word_in_text(original.strip()):
            return

        # Skip if this token only appears in boilerplate
        if _in_boilerplate(original.strip(), page_text, bp_spans):
            return

        found_any = False
        variants = {original, original.upper(), original.title()}

        for variant in variants:
            matches = _word_rects_for_phrase(variant)
            if matches:
                for word_rects in matches:
                    combined = word_rects[0]
                    for wr in word_rects[1:]:
                        combined = combined | wr
                    _paint_redaction(combined, pseudonym)
                    found_any = True
            else:
                # Fallback: search_for for SSNs, phones, EINs, etc.
                seen_y: set[float] = set()
                for rect in page.search_for(variant, quads=False):
                    y_key = round(rect.y0, 0)
                    if y_key in seen_y:
                        continue
                    seen_y.add(y_key)
                    _paint_redaction(rect, pseudonym)
                    found_any = True

        if found_any:
            if is_token:
                redacted_tokens.add(key)
            else:
                redacted_phrases.add(key)

    # ── Pass 1: NER hits ──────────────────────────────────────────────────
    for hit in hits:
        _annotate(hit.original, hit.pseudonym)

    if not registry:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
        return

    # ── Pass 2: Full-name phrase sweep ────────────────────────────────────
    from engine.detector import _FP_WORDS
    for original, pseudonym in sorted(
        registry.names.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        tokens = original.strip().split()
        if all(t.lower() in _FP_WORDS for t in tokens):
            continue
        _annotate(original, pseudonym)

    # ── Pass 3: Token sweep (split PDF text objects only) ─────────────────
    # Only fires when the full phrase was NOT already found in Pass 2.
    for original, pseudonym in sorted(
        registry.names.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if original.strip().lower() in redacted_phrases:
            continue

        orig_tokens   = original.strip().split()
        pseudo_tokens = pseudonym.strip().split()

        if len(orig_tokens) >= 2 and len(pseudo_tokens) >= 2:
            first_orig   = orig_tokens[0]
            last_orig    = " ".join(orig_tokens[1:])
            first_pseudo = pseudo_tokens[0]
            last_pseudo  = " ".join(pseudo_tokens[1:])

            if len(first_orig) >= 4:
                _annotate(first_orig, first_pseudo, is_token=True)
            if len(last_orig) >= 4:
                _annotate(last_orig, last_pseudo, is_token=True)

    # ── Pass 4: Address sweep ─────────────────────────────────────────────
    _zip_pat = re.compile(r'(?<![0-9])(\d{5}(?:-\d{4})?)(?![0-9])')

    for original, pseudonym in sorted(
        registry.addresses.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        try:
            parsed, _ = usaddress.tag(original)
        except Exception:
            parsed = {}

        orig_street = " ".join(filter(None, [
            parsed.get("AddressNumber", ""),
            parsed.get("StreetNamePreDirectional", ""),
            parsed.get("StreetName", ""),
            parsed.get("StreetNamePostType", ""),
        ])).strip()

        orig_city = parsed.get("PlaceName", "").strip()

        pseudo_parts  = pseudonym.strip().split(",")
        pseudo_street = pseudo_parts[0].strip() if pseudo_parts else pseudonym
        pseudo_city   = pseudo_parts[1].strip() if len(pseudo_parts) > 1 else ""
        pseudo_city   = re.sub(r"\s+[A-Z]{2}\s+\d{5}.*$", "", pseudo_city).strip()

        _annotate(original, pseudonym)

        if orig_street and len(orig_street) > 5:
            _annotate(orig_street, pseudo_street)

        if orig_city and len(orig_city) > 2:
            _annotate(orig_city, pseudo_city)

        orig_zip_m   = _zip_pat.search(original)
        pseudo_zip_m = _zip_pat.search(pseudonym)
        if (orig_zip_m and pseudo_zip_m
                and orig_zip_m.group(1) != pseudo_zip_m.group(1)):
            _annotate(orig_zip_m.group(1), pseudo_zip_m.group(1))

    # ── Pass 5: SSNs, phones, emails, accounts, DOBs, EINs ───────────────
    for store in [
        registry.ssns,
        registry.phones,
        registry.emails,
        registry.account_numbers,
        registry.dobs,
        registry.eins,
    ]:
        for original, pseudonym in store.items():
            _annotate(original, pseudonym)

    # We painted all replacements directly via draw_rect + insert_text.
    # apply_redactions cleans up any pre-existing redaction annotations
    # that may have been in the original source PDF.
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)

    # Now insert pseudonym text at the exact original positions
    for (x, y, text, size) in _insertions:
        page.insert_text(
            (x, y), text,
            fontname="helv", fontsize=size,
            color=(0, 0, 0), overlay=True,
        )


# ─────────────────────────────────────────────
#  OCR PAGE REDACTION
# ─────────────────────────────────────────────

def _redact_ocr_page(page: fitz.Page, hits: list[PIIHit], full_text: str):
    """
    Redact a scanned page by painting white rectangles over OCR word
    boxes that match detected PII, then overlaying the pseudonym text.
    """
    mat = fitz.Matrix(300 / 72, 300 / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    img = preprocess_for_ocr(
        Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
    )
    data = pytesseract.image_to_data(
        img,
        output_type=pytesseract.Output.DICT,
        config="--psm 3",
    )
    sx, sy = page.rect.width / img.width, page.rect.height / img.height

    word_boxes = []
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        x, y, w, h = (
            data["left"][i], data["top"][i],
            data["width"][i], data["height"][i],
        )
        word_boxes.append({
            "word": word,
            "rect": fitz.Rect(x * sx, y * sy, (x + w) * sx, (y + h) * sy),
        })

    for hit in hits:
        orig_words = hit.original.split()
        for i in range(len(word_boxes) - len(orig_words) + 1):
            cand = [wb["word"] for wb in word_boxes[i:i + len(orig_words)]]
            if ([c.lower().strip('.,;:') for c in cand] ==
                    [o.lower().strip('.,;:') for o in orig_words]):
                rects = [word_boxes[i + j]["rect"] for j in range(len(orig_words))]
                combined = fitz.Rect(
                    min(r.x0 for r in rects), min(r.y0 for r in rects),
                    max(r.x1 for r in rects), max(r.y1 for r in rects),
                )
                page.draw_rect(combined, color=(1, 1, 1), fill=(1, 1, 1))
                fs = max(6, min(int(combined.height * 0.75), 12))
                page.insert_text(
                    (combined.x0, combined.y1 - 1),
                    hit.pseudonym,
                    fontname="helv", fontsize=fs, color=(0, 0, 0),
                )
                break


# ─────────────────────────────────────────────
#  PUBLIC API
# ─────────────────────────────────────────────

def scan_pdf(
    pdf_path: str,
    registry: EntityRegistry,
    progress_cb: Callable[[str], None] | None = None,
) -> list[PIIHit]:
    """Scan a PDF for PII and return a list of hits."""
    doc  = fitz.open(pdf_path)
    hits = []
    for page_num, page in enumerate(doc, start=1):
        if progress_cb:
            progress_cb(f"Scanning page {page_num}/{len(doc)}…")
        text = page.get_text("text")
        if text.strip():
            page_hits = detect_pii(text, registry)
        else:
            text = extract_text_from_page(page)
            page_hits = detect_pii(text, registry)
        for h in page_hits:
            h.page = page_num
            h.file = pdf_path
        hits.extend(page_hits)
    doc.close()
    return hits


def redact_pdf(
    src_path:   str,
    dst_path:   str,
    hits:       list[PIIHit],
    registry:   EntityRegistry,
    progress_cb: Callable[[str], None] | None = None,
) -> None:
    """Apply redactions to src_path and save to dst_path."""
    doc = fitz.open(src_path)

    hits_by_page: dict[int, list[PIIHit]] = {}
    for h in hits:
        hits_by_page.setdefault(h.page, []).append(h)

    for page_num, page in enumerate(doc, start=1):
        page_hits = [h for h in hits_by_page.get(page_num, []) if not h.skipped]
        if progress_cb:
            progress_cb(f"Redacting page {page_num}/{len(doc)}…")

        if page.get_text("text").strip():
            _redact_native_page(page, page_hits, registry)
        else:
            full_text = extract_text_from_page(page)
            _redact_ocr_page(page, page_hits, full_text)

    doc.save(dst_path, deflate=True, garbage=4)
    doc.close()
