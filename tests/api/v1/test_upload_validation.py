"""Unit tests for upload magic-bytes + size + extension validation."""

from __future__ import annotations

import pytest

from app.core.exceptions import ValidationError
from app.core.settings import Settings
from app.services.document_service import detect_extension, validate_upload_bytes


def test_detect_extension_handles_paths() -> None:
    """Extension detection strips directories and normalizes case."""
    assert detect_extension("report.PDF") == "pdf"
    assert detect_extension("C:\\docs\\scan.Tiff") == "tiff"
    assert detect_extension("no-extension") == ""
    assert detect_extension("archive.tar.gz") == "gz"


def test_validate_accepts_real_pdf_header(test_settings: Settings) -> None:
    """A %PDF- header with .pdf extension passes."""
    data = b"%PDF-1.7 fake body" + b"\x00" * 64
    ext, mime = validate_upload_bytes(test_settings, filename="report.pdf", data=data)
    assert ext == "pdf"
    assert mime == "application/pdf"


def test_validate_rejects_mismatched_magic(test_settings: Settings) -> None:
    """A PNG header masquerading as .pdf must be rejected."""
    data = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    with pytest.raises(ValidationError, match="does not match"):
        validate_upload_bytes(test_settings, filename="evil.pdf", data=data)


def test_validate_rejects_disallowed_extension(test_settings: Settings) -> None:
    """Extensions outside the allow-list are rejected before sniffing."""
    with pytest.raises(ValidationError, match="not allowed"):
        validate_upload_bytes(test_settings, filename="run.exe", data=b"MZ" + b"\x00" * 64)


def test_validate_rejects_empty_and_oversize(test_settings: Settings) -> None:
    """Empty files and files above the MB cap are rejected."""
    with pytest.raises(ValidationError, match="empty"):
        validate_upload_bytes(test_settings, filename="a.pdf", data=b"")
    big = b"%PDF-" + b"\x00" * (test_settings.file_upload.max_upload_size_mb * 1024 * 1024 + 1)
    with pytest.raises(ValidationError, match="exceeds"):
        validate_upload_bytes(test_settings, filename="big.pdf", data=big)
