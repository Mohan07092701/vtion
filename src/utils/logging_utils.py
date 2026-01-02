"""
Logging Utilities (PRODUCTION – FINAL v2)
----------------------------------------
Centralized, safe logging initialization.

Guarantees:
- no duplicate handlers
- safe for repeated imports
- gradio/httpx safe
- thread-safe init
- no flush-on-closed-file crashes
"""

import logging
import os
import threading
from typing import Dict


# ---------------------------------------------------------------------
# Safe File Handler
# ---------------------------------------------------------------------

class SafeFileHandler(logging.FileHandler):
    """
    FileHandler that never crashes if stream is already closed
    (required for Gradio / httpx lifecycle).
    """

    def emit(self, record):
        try:
            super().emit(record)
        except (ValueError, OSError):
            # Stream already closed (Gradio shutdown / reload)
            pass


# ---------------------------------------------------------------------
# Global init lock (CRITICAL)
# ---------------------------------------------------------------------

_LOG_INIT_LOCK = threading.Lock()


def setup_logging(cfg: Dict):
    """
    Initializes application-wide logging.

    Args:
        cfg: logging section from config.yaml
    """

    log_level = str(cfg.get("level", "INFO")).upper()
    log_dir = cfg.get("logs") or cfg.get("log_dir") or "./logs"

    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "saree_vton.log")

    level = getattr(logging, log_level, logging.INFO)
    root_logger = logging.getLogger()

    # --------------------------------------------------
    # HARD GUARD: thread-safe, init only once
    # --------------------------------------------------
    with _LOG_INIT_LOCK:
        if getattr(root_logger, "_saree_logging_initialized", False):
            return
        root_logger._saree_logging_initialized = True

        root_logger.setLevel(level)

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # --------------------------------------------------
        # Remove any pre-existing handlers (Jupyter / Gradio)
        # --------------------------------------------------
        for h in list(root_logger.handlers):
            try:
                root_logger.removeHandler(h)
                h.close()
            except Exception:
                pass

        # --------------------------------------------------
        # Console handler
        # --------------------------------------------------
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        # --------------------------------------------------
        # File handler (SAFE)
        # --------------------------------------------------
        file_handler = SafeFileHandler(
            log_file,
            mode="a",
            encoding="utf-8",
            delay=True,   # 🔧 important for Gradio reloads
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)

        # --------------------------------------------------
        # Silence noisy libraries
        # --------------------------------------------------
        for noisy in (
            "httpx",
            "gradio",
            "matplotlib",
            "PIL",
            "diffusers",
            "transformers",
            "mediapipe",
            "urllib3",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        root_logger.info("✅ Logging initialized (Gradio/FastAPI-safe)")
