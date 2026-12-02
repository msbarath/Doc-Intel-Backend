from __future__ import annotations

from fastapi import APIRouter

from . import (
    activity_router,
    admin_router,
    auth_router,
    compare_router,
    documents_router,
    graph_router,
    preferences_router,
    query_router,
    synthesis_router,
)

api_v1_router = APIRouter()


api_v1_router.include_router(auth_router, prefix="/auth")
api_v1_router.include_router(documents_router, prefix="/documents")
api_v1_router.include_router(query_router, prefix="/query")
api_v1_router.include_router(compare_router, prefix="/compare")
api_v1_router.include_router(graph_router, prefix="/graph")
api_v1_router.include_router(admin_router, prefix="/admin")
api_v1_router.include_router(synthesis_router, prefix="/synthesis")
api_v1_router.include_router(activity_router, prefix="/activity")
api_v1_router.include_router(preferences_router, prefix="/preferences")


__all__ = ["api_v1_router"]
