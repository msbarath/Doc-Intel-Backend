"""Text extraction with OCR fallback for Phase 2 ingestion.

Dispatches on file extension: PDFs via pypdf (per-page text), DOCX via
python-docx, images via Tesseract OCR. When a PDF page yields no text, an
OCR fallback is attempted if page images can be rendered; when the OCR
binary is absent the page is returned with empty text and
``ocr_attempted=True`` instead of raising, so pipelines degrade loudly
via metadata rather than crashing.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_OCR_MIN_CHARS = 16


@dataclass(frozen=True)
class ExtractedPage:
    """A single extracted page with provenance metadata."""

    page_number: int | None
    text: str
    ocr_used: bool = False
    ocr_attempted: bool = False
    extra: dict[str, str] = field(default_factory=dict)


def _try_ocr_image(image_bytes: bytes) -> tuple[str, bool, bool]:
    """Run Tesseract on raw image bytes, degrading gracefully.

    Returns:
        Tuple of (text, ocr_used, ocr_attempted). When Tesseract or Pillow
        is unavailable, returns ("", False, True) without raising.
    """
    try:
        import pytesseract
        from PIL import Image
    except Exception as exc:
        # No Tesseract installed: log a one-liner (not a full traceback) so
        # logs stay scannable when image uploads are common.
        logger.info("OCR dependencies unavailable; skipping OCR (%s)", exc.__class__.__name__)
        return "", False, True
    try:
        image = Image.open(io.BytesIO(image_bytes))
        text = str(pytesseract.image_to_string(image) or "")
        return text.strip(), bool(text.strip()), True
    except Exception as exc:
        logger.warning("OCR processing failed: %s", exc)
        return "", False, True


def extract_pdf_pages(data: bytes) -> list[ExtractedPage]:
    """Extract per-page text from PDF bytes with OCR fallback metadata.

    Raises:
        ValueError: If the bytes are not a readable PDF.
    """
    try:
        from pypdf import PdfReader
    except Exception as exc:
        raise ValueError("PDF support unavailable: pypdf not installed") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Unreadable PDF: {exc}") from exc
    if getattr(reader, "is_encrypted", False):
        try:
            decrypted = reader.decrypt("")
            if not decrypted:
                raise ValueError("Encrypted PDF is not supported")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Encrypted PDF is not supported: {exc}") from exc
    pages: list[ExtractedPage] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:
            logger.warning("PDF text extraction failed", extra={"page": index}, exc_info=exc)
            text = ""
        ocr_used, ocr_attempted = False, False
        if len(text) < _OCR_MIN_CHARS:
            # OCR fallback: only attempted when embedded images exist and a
            # renderer is available; otherwise degrade with metadata flags.
            ocr_attempted = True
            try:
                images = list(page.images or [])
            except Exception as exc:
                logger.debug("PDF image listing failed; skipping OCR", exc_info=exc)
                images = []
            if images:
                combined: list[str] = []
                for img in images:
                    try:
                        raw = bytes(img.data)
                    except Exception as exc:
                        logger.debug("Skipping unreadable PDF image", exc_info=exc)
                        continue
                    ocr_text, used, _ = _try_ocr_image(raw)
                    if used:
                        combined.append(ocr_text)
                if combined:
                    text = "\n".join(combined).strip()
                    ocr_used = True
        pages.append(
            ExtractedPage(
                page_number=index,
                text=text,
                ocr_used=ocr_used,
                ocr_attempted=ocr_attempted or ocr_used,
            )
        )
    if not pages:
        raise ValueError("PDF contains no pages")
    return pages


_MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
_MAX_DOCX_ENTRIES = 10_000


def _check_docx_zip_bounds(data: bytes) -> None:
    """Guard against zip-bomb DOCX payloads before python-docx inflates XML."""
    import zipfile

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_DOCX_ENTRIES:
                raise ValueError("DOCX archive contains too many entries")
            total_uncompressed = sum(max(0, info.file_size) for info in infos)
            if total_uncompressed > _MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ValueError("DOCX archive exceeds uncompressed size limit")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Unreadable DOCX: {exc}") from exc


def extract_docx_pages(data: bytes) -> list[ExtractedPage]:
    """Extract DOCX paragraphs as a single logical unit.

    DOCX is flow layout without pages, so ``page_number`` is None — every
    downstream citation renders "page —" instead of a fabricated "p.1".

    Raises:
        ValueError: If the bytes are not a readable DOCX or exceed zip bounds.
    """
    _check_docx_zip_bounds(data)
    try:
        import docx
    except Exception as exc:
        raise ValueError("DOCX support unavailable: python-docx not installed") from exc
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Unreadable DOCX: {exc}") from exc
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    tables_text: list[str] = []
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                tables_text.append(" | ".join(cells))
    combined = "\n".join(paragraphs + tables_text).strip()
    return [ExtractedPage(page_number=None, text=combined)]


def extract_text_pages(data: bytes) -> list[ExtractedPage]:
    """Extract plain-text files as a single logical unit.

    Raises:
        ValueError: If the input looks binary (contains NUL bytes) or is blank.
    """
    if b"\x00" in data[:65536]:
        raise ValueError("Plain-text file appears to contain binary data")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1", errors="replace")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Text file is empty")
    return [ExtractedPage(page_number=None, text=cleaned)]


def extract_image_page(data: bytes) -> list[ExtractedPage]:
    """Extract a single image via OCR, degrading gracefully without Tesseract."""
    text, used, attempted = _try_ocr_image(data)
    return [ExtractedPage(page_number=None, text=text, ocr_used=used, ocr_attempted=attempted)]


def extract_pages(*, filename: str, data: bytes) -> list[ExtractedPage]:
    """Dispatch extraction by file extension.

    Raises:
        ValueError: For empty input, unsupported extensions, or unreadable files.
    """
    if not data:
        raise ValueError("Cannot extract from empty input")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "pdf":
        return extract_pdf_pages(data)
    if ext == "docx":
        return extract_docx_pages(data)
    if ext == "txt":
        return extract_text_pages(data)
    if ext in {"png", "jpg", "jpeg", "tiff", "tif"}:
        return extract_image_page(data)
    raise ValueError(f"Unsupported extension for extraction: '.{ext}'")


__all__ = [
    "ExtractedPage",
    "extract_pages",
    "extract_pdf_pages",
    "extract_docx_pages",
    "extract_text_pages",
    "extract_image_page",
]
