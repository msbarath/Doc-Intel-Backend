"""Service-layer exports for Phase 1-2.

NOTE: ``qa_service`` is intentionally NOT re-exported here: it depends on
``app.rag`` modules while ``app.rag.retriever`` depends on
``app.services.vector_service``, so eager re-export would create a circular
import. Import it directly as ``app.services.qa_service``.
"""

from __future__ import annotations

from .auth_service import (
    authenticate_user,
    register_user,
    revoke_refresh_token,
    rotate_refresh_token,
)
from .document_service import (
    create_document,
    detect_extension,
    get_document,
    list_documents,
    validate_upload_bytes,
)
from .processing_service import ProcessPlan, build_process_plan
from .storage_service import build_object_key, ensure_bucket, put_bytes
from .vector_service import (
    collection_name,
    deterministic_point_id,
    ensure_collection,
    upsert_points,
)

__all__ = [
    "authenticate_user",
    "register_user",
    "revoke_refresh_token",
    "rotate_refresh_token",
    "create_document",
    "detect_extension",
    "get_document",
    "list_documents",
    "validate_upload_bytes",
    "ProcessPlan",
    "build_process_plan",
    "build_object_key",
    "ensure_bucket",
    "put_bytes",
    "collection_name",
    "deterministic_point_id",
    "ensure_collection",
    "upsert_points",
]
