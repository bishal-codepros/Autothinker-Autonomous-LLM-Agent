import logging
import os
from datetime import datetime
from .config import LOG_DIR, LOG_FILE_FORMAT, ERROR_LOG_FILE_FORMAT


def setup_logger() -> tuple[logging.Logger, logging.FileHandler]:
    """Configure the 'autothinker' logger with console + two file handlers."""
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger("autothinker")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # Console — INFO and above, minimal format
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(console)

    # Info file — everything
    info_path = os.path.join(LOG_DIR, datetime.now().strftime(LOG_FILE_FORMAT))
    info_fh = logging.FileHandler(info_path, encoding="utf-8")
    info_fh.setLevel(logging.INFO)
    info_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logger.addHandler(info_fh)

    # Error file — errors only, with timestamps
    err_path = os.path.join(LOG_DIR, datetime.now().strftime(ERROR_LOG_FILE_FORMAT))
    err_fh = logging.FileHandler(err_path, encoding="utf-8")
    err_fh.setLevel(logging.ERROR)
    err_fh.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(module)s: %(message)s")
    )
    logger.addHandler(err_fh)

    return logger, info_fh


def get_logger() -> logging.Logger:
    return logging.getLogger("autothinker")
