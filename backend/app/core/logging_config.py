"""Centralized safe structured logging for ShiftGuard (excludes patient payloads and secrets)."""

import logging
import sys


def setup_logging(level: str = "INFO") -> logging.Logger:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    return logging.getLogger("shiftguard")


def log_safe_inference_event(
    logger: logging.Logger,
    request_id: str,
    endpoint: str,
    task_id: str,
    prediction_status: str,
    latency_ms: float,
) -> None:
    """Log strictly operational metadata without raw patient inputs or clinical values."""
    logger.info(
        "api_event request_id=%s endpoint=%s task_id=%s status=%s latency_ms=%.2f",
        request_id,
        endpoint,
        task_id,
        prediction_status,
        latency_ms,
    )
