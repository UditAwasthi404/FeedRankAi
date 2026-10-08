from datetime import datetime
from fastapi import APIRouter
from feedrankai.app.models.schemas import HealthResponse

router = APIRouter()

# Uptime baseline tracking
START_TIME = datetime.now()


@router.get("", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """
    Computes system operational uptime status and base package versions.
    """
    uptime_delta = datetime.now() - START_TIME
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        uptime=str(uptime_delta)
    )
