"""v1 API routers — thin re-export over per-domain modules.

Each domain lives in its own module (auth, documents, query, compare, graph,
admin, synthesis) so routers stay thin and services stay fat. Import routers
from their domain modules directly; this package only re-exports for
backwards compatibility with `app.api.v1.router`.
"""

from __future__ import annotations

from .activity import activity_router
from .admin import admin_router
from .auth import auth_router
from .compare import compare_router
from .documents import documents_router
from .graph import graph_router
from .preferences import preferences_router
from .query import query_router
from .synthesis import synthesis_router

__all__ = [
    "activity_router",
    "auth_router",
    "documents_router",
    "query_router",
    "compare_router",
    "graph_router",
    "admin_router",
    "synthesis_router",
    "preferences_router",
]
