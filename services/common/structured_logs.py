import json
import logging
import sys

from datetime import datetime, timezone


logger = logging.getLogger("resilienceflow")

logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(message)s")
    )
    logger.addHandler(handler)


def log_request(service, method, endpoint, status, duration):

    if status >= 500:
        level = "ERROR"
    elif status >= 400:
        level = "WARNING"
    else:
        level = "INFO"

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "event": "http_request",
        "service": service,
        "method": method,
        "endpoint": endpoint,
        "status_code": status,
        "duration_ms": round(duration * 1000, 3),
        "success": status < 400
    }

    logger.log(
        getattr(logging, level),
        json.dumps(event, ensure_ascii=False)
    )
