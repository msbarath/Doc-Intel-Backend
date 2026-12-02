"""End-to-end verification with PDF, DOCX, TXT, scanned image, large, and corrupt samples."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient


@pytest.fixture
def e2e_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Isolated standalone Settings for E2E sample verification."""
    from app.core import settings as settings_mod
    from app.db.session import _reset_db_state

    _reset_db_state()
    settings_mod._cached_settings = None
    data_dir = tmp_path / "e2e_data"
    env = {
        "APP__ENV": "local",
        "APP__STANDALONE": "true",
        "APP__DATA_DIR": str(data_dir),
        "POSTGRES__DSN": "postgresql+asyncpg://postgres:postgres@localhost:5432/unused",
        "REDIS__DSN": "redis://localhost:6379/1",
        "QDRANT__HOST": "localhost",
        "QDRANT__PORT": "6333",
        "S3__ENDPOINT": "localhost:9000",
        "S3__ACCESS_KEY": "minioadmin",
        "S3__SECRET_KEY": "minioadmin",
        "S3__BUCKET_NAME": "unused",
        "S3__REGION": "us-east-1",
        "AUTH__JWT_SECRET": "e2e-test-secret-key-please-change-0123456789abcdef012345",
        "AUTH__ALGORITHM": "HS256",
        "AUTH__ARGON2_TIME_COST": "1",
        "AUTH__ARGON2_MEMORY_COST_KIB": "8192",
        "AUTH__ARGON2_PARALLELISM": "1",
        "RATE_LIMIT__DEFAULT_REQUESTS_PER_MINUTE": "600",
        "RATE_LIMIT__UPLOAD_REQUESTS_PER_MINUTE": "120",
        "RATE_LIMIT__AUTH_REQUESTS_PER_MINUTE": "120",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    from app.core.settings import get_settings

    yield get_settings()
    _reset_db_state()
    settings_mod._cached_settings = None


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    import docx

    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_minimal_pdf_bytes() -> bytes:
    """Create a minimal valid 1-page PDF with extractable text."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 44 >> stream\n"
        b"BT /F1 12 Tf 72 720 Td (Hello PDF World) Tj ET\n"
        b"endstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000241 00000 n \n"
        b"0000000335 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n405\n%%EOF\n"
    )


def _make_png_bytes() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_e2e_samples_lifecycle_and_isolation(e2e_settings: Any) -> None:
    """Exercise /health, /ready, auth, samples (PDF/DOCX/TXT/scan/large/corrupt), and delete."""
    from app.main import create_app

    app = create_app(e2e_settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            ready = await client.get("/ready")
            assert ready.status_code == 200
            assert ready.json()["status"] == "ready"

            reg_a = await client.post(
                "/api/v1/auth/register",
                json={"email": "alice@example.com", "name": "Alice", "password": "Password123!"},
            )
            assert reg_a.status_code == 201
            token_a = reg_a.json()["access_token"]
            headers_a = {"Authorization": f"Bearer {token_a}"}

            reg_b = await client.post(
                "/api/v1/auth/register",
                json={"email": "bob@example.com", "name": "Bob", "password": "Password123!"},
            )
            assert reg_b.status_code == 201
            headers_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}

            # 1. Corrupt PDF rejected at upload
            bad_pdf = await client.post(
                "/api/v1/documents",
                headers=headers_a,
                files={"file": ("corrupt.pdf", b"not-a-pdf-payload", "application/pdf")},
            )
            assert bad_pdf.status_code == 422

            # 2. PDF, DOCX, TXT, Large TXT uploads + processing + export
            samples = [
                ("sample.pdf", _make_minimal_pdf_bytes(), "application/pdf"),
                (
                    "sample.docx",
                    _make_docx_bytes(["Quantum computing uses qubits for parallel search."]),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
                ("notes.txt", b"Aurora protocol operates at 42 MHz.", "text/plain"),
                (
                    "large.txt",
                    (
                        "\n\n".join(
                            f"Paragraph {i}: distributed consensus latency." for i in range(200)
                        )
                    ).encode(),
                    "text/plain",
                ),
            ]
            doc_ids: list[str] = []
            for fname, content, mime in samples:
                up = await client.post(
                    "/api/v1/documents",
                    headers=headers_a,
                    files={"file": (fname, content, mime)},
                )
                assert up.status_code == 201, up.text
                doc_id = up.json()["id"]
                doc_ids.append(doc_id)

                st_data: dict[str, Any] = {}
                for _ in range(100):
                    st = await client.get(f"/api/v1/documents/{doc_id}/status", headers=headers_a)
                    assert st.status_code == 200
                    st_data = st.json()
                    if st_data["status"] == "ready":
                        break
                    await asyncio.sleep(0.1)
                assert st_data.get("status") == "ready", st_data
                assert st_data.get("chunk_count", 0) >= 1

                exp = await client.get(f"/api/v1/documents/{doc_id}/export", headers=headers_a)
                assert exp.status_code == 200
                assert "attachment;" in exp.headers.get("content-disposition", "")

                # Cross-user isolation check
                iso = await client.get(f"/api/v1/documents/{doc_id}/export", headers=headers_b)
                assert iso.status_code == 404

            # 3. Scanned PNG upload (no crash even if Tesseract absent)
            up_img = await client.post(
                "/api/v1/documents",
                headers=headers_a,
                files={"file": ("scan.png", _make_png_bytes(), "image/png")},
            )
            assert up_img.status_code == 201

            # 4. Concurrent load smoke on query + upload
            async def _ask(i: int) -> int:
                r = await client.post(
                    "/api/v1/query/ask",
                    headers=headers_a,
                    json={"question": f"What is unrelated topic {i}?"},
                )
                return r.status_code

            statuses = await asyncio.gather(*[_ask(i) for i in range(10)])
            assert all(code == 200 for code in statuses)

            # 5. Cleanup delete
            for doc_id in doc_ids:
                d = await client.delete(f"/api/v1/documents/{doc_id}", headers=headers_a)
                assert d.status_code == 204
                gone = await client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
                assert gone.status_code == 404
