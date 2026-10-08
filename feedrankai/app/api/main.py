from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from feedrankai.app.config.settings import Settings
from feedrankai.app.config.logging import setup_logging

logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI Lifespan handler executing startup and shutdown triggers.
    Loads setting parameters, configures JSON structured logging files.
    """
    settings = Settings()
    # Execute logging setups
    setup_logging(log_level_str=settings.log_level, log_dir=settings.logs_dir)
    logger.info("Initializing FeedRankAI FastAPI applications...")
    
    # Ensure plots directory structure is available for static mounting
    plots_dir = Path(settings.experiments_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    yield
    logger.info("Tearing down FeedRankAI FastAPI applications...")


def create_app() -> FastAPI:
    """
    FastAPI application constructor.
    Mounts CORSMiddleware, mount static routing to serve dynamic plot images.
    """
    app = FastAPI(
        title="FeedRankAI Engine",
        description="A production-style recommendation engine API portfolio app.",
        version="0.1.0",
        lifespan=lifespan
    )

    # Configure CORS policy allowing connection strings from standard dev ports
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount experiment directories static endpoints serving pre-rendered plots
    settings = Settings()
    app.mount(
        "/experiments-static",
        StaticFiles(directory=settings.experiments_dir),
        name="experiments-static"
    )

    # Register router branches
    from feedrankai.app.api.routers.health import router as health_router
    from feedrankai.app.api.routers.feed import router as feed_router
    from feedrankai.app.api.routers.experiments import router as experiments_router

    app.include_router(health_router, prefix="/health", tags=["Health"])
    app.include_router(feed_router, prefix="/feed", tags=["Feeds"])
    app.include_router(experiments_router, prefix="/experiments", tags=["Experiments"])

    return app
