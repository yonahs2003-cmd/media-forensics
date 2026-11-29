"""
Centralized structured logging for the Media Authenticity Engine.

Replaces scattered print() and warnings.warn() calls with a consistent,
configurable logging system. Log level is controlled via the LOG_LEVEL
environment variable (default: INFO).

Usage:
    from logger import logger
    logger.info("Analysis started", extra={"case_id": cid})
    logger.warning("Detector failed", extra={"detector": "ela", "error": str(e)})
"""

import logging
import os
import sys
from datetime import datetime, timezone


class StructuredFormatter(logging.Formatter):
    """Formatter that outputs structured, easily-parseable log lines.

    Format: [TIMESTAMP] LEVEL    module  — message  {extra_key=extra_val ...}
    """

    LEVEL_COLORS = {
        "DEBUG": "\033[36m",     # cyan
        "INFO": "\033[32m",      # green
        "WARNING": "\033[33m",   # yellow
        "ERROR": "\033[31m",     # red
        "CRITICAL": "\033[35m",  # magenta
    }
    RESET = "\033[0m"

    def __init__(self, use_color: bool = True):
        super().__init__()
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        level = record.levelname.ljust(8)
        module = record.name.split(".")[-1].ljust(16)

        # Collect extra fields (skip standard LogRecord attributes)
        _STANDARD = logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
        extras = {
            k: v for k, v in record.__dict__.items()
            if k not in _STANDARD and k not in ("message", "msg")
        }
        extra_str = "  " + " ".join(f"{k}={v}" for k, v in extras.items()) if extras else ""

        msg = record.getMessage()

        if self.use_color and sys.stderr.isatty():
            color = self.LEVEL_COLORS.get(record.levelname, "")
            s = f"\033[90m[{ts}]\033[0m {color}{level}{self.RESET} {module} — {msg}{extra_str}"
        else:
            s = f"[{ts}] {level} {module} — {msg}{extra_str}"

        if record.exc_info:
            if not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
            if s[-1:] != "\n":
                s = s + "\n"
            s = s + record.exc_text

        return s


def _setup_logger() -> logging.Logger:
    """Configure and return the application-wide logger."""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()

    root_logger = logging.getLogger("forensics")
    root_logger.setLevel(getattr(logging, log_level, logging.INFO))

    # Avoid adding duplicate handlers on reload
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        use_color = os.getenv("LOG_NO_COLOR", "").lower() != "true"
        handler.setFormatter(StructuredFormatter(use_color=use_color))
        root_logger.addHandler(handler)

    return root_logger


logger = _setup_logger()


def get_logger(name: str) -> logging.Logger:
    """Get a child logger for a specific module.

    Usage:
        from logger import get_logger
        log = get_logger(__name__)
        log.info("Detector initialized")
    """
    return logger.getChild(name)
