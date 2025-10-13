
# Centralized logging configuration for the application (creates logs/logs.txt at root level)

# my_loggers.py
import logging
import os
# from logging.handlers import TimedRotatingFileHandler
from concurrent_log_handler import ConcurrentRotatingFileHandler as TimedRotatingFileHandler


# Define a single root directory for all logs
LOGS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..","logs"))
os.makedirs(LOGS_DIR, exist_ok=True)

class InfoLogger:
    """A logger for general application information and events."""
    def __init__(self, name="app_logger"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
        
        if not self.logger.handlers:
            # File handler with daily rotation, keeping 7 backups
            log_file = os.path.join(LOGS_DIR, "app.log")
            file_handler = TimedRotatingFileHandler(
                log_file,
                mode="a",
                maxBytes=10 * 1024 * 1024,  # 10 MB
                backupCount=10
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            
            # Console handler
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)
            self.logger.addHandler(stream_handler)

    def log(self, message: str):
        """Logs an INFO level message."""
        self.logger.info(message)

class ErrorLogger:
    """A dedicated logger for error and exception handling."""
    def __init__(self, name="error_logger"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.ERROR)
        
        error_formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(funcName)s - %(lineno)d - %(message)s"
        )
        
        if not self.logger.handlers:
            # File handler with daily rotation, keeping 7 backups
            log_file = os.path.join(LOGS_DIR, "errors.log")
            file_handler = TimedRotatingFileHandler(
                log_file,
                mode="a",
                maxBytes=10 * 1024 * 1024,  # 10 MB
                backupCount=5
            )
            file_handler.setFormatter(error_formatter)
            self.logger.addHandler(file_handler)
            self.logger.propagate = False  # Crucial: prevents errors from bubbling up to the info logger

    def log(self, message: str):
        """Logs an ERROR level message."""
        self.logger.error(message)