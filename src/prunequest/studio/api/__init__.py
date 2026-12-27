"""
PruneQuest Studio API routes package.
"""

from fastapi import APIRouter
from prunequest.studio.api.routes_system import router as system_router
from prunequest.studio.api.routes_models import router as models_router
from prunequest.studio.api.routes_benchmarks import router as benchmarks_router
from prunequest.studio.api.routes_optimization import router as optimization_router
from prunequest.studio.api.routes_runs import router as runs_router
from prunequest.studio.api.routes_export import router as export_router
from prunequest.studio.api.routes_chat import router as chat_router
from prunequest.studio.api.routes_openai import router as openai_router

api_router = APIRouter()
api_router.include_router(system_router)
api_router.include_router(models_router)
api_router.include_router(benchmarks_router)
api_router.include_router(optimization_router)
api_router.include_router(runs_router)
api_router.include_router(export_router)
api_router.include_router(chat_router)
api_router.include_router(openai_router)

__all__ = ["api_router"]
