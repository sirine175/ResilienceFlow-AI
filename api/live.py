from fastapi import APIRouter, HTTPException

from src.live_inference import LiveMonitor

router = APIRouter(prefix="/live", tags=["Live"])

monitor = LiveMonitor()


@router.post("/start")
def start_live():

    try:
        return monitor.start()

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        )


@router.get("/snapshot")
def live_snapshot():

    try:
        return monitor.snapshot()

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        )
