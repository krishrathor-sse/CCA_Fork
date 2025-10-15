# app/src/logger.py

import logging
import sys
from concurrent_log_handler import ConcurrentRotatingFileHandler
from app.core import config

# --- Configuration ---
LOG_FORMAT = "%(asctime)s - %(levelname)s - [%(name)s:%(funcName)s:%(lineno)d] - %(message)s"


def get_logger(name: str) -> logging.Logger:
    """
    Initializes and retrieves a logger instance with predefined handlers.
    Avoids duplicate handler attachment.
    """
    logger = logging.getLogger(name)

    # Check if handlers are already configured to prevent duplication
    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.INFO)

    # --- Handlers ---
    # Console handler for real-time output
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    console_handler.setLevel(logging.INFO)

    # Rotating file handler for general logs
    info_file_handler = ConcurrentRotatingFileHandler(
        config.LOGS_DIR / "app.log", "a", maxBytes=10 * 1024 * 1024, backupCount=10
    )
    info_file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    info_file_handler.setLevel(logging.INFO)

    # Rotating file handler specifically for errors
    error_file_handler = ConcurrentRotatingFileHandler(
        config.LOGS_DIR / "errors.log", "a", maxBytes=10 * 1024 * 1024, backupCount=5
    )
    error_file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    error_file_handler.setLevel(logging.ERROR)

    logger.addHandler(console_handler)
    logger.addHandler(info_file_handler)
    logger.addHandler(error_file_handler)

    # Prevent logs from bubbling up to the root logger
    logger.propagate = False

    return logger