import logging
import os
from datetime import datetime
from .config import LOG_DIR, LOG_FILE_FORMAT

# Define a new format for error logs if desired, or use a default one.
ERROR_LOG_FILE_FORMAT = "error_%Y%m%d.txt" # New format for error file name

def setup_logger():
    """Sets up the global logger with INFO and ERROR file handlers and an INFO console handler."""
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)

    logger = logging.getLogger("autothinker")
    logger.setLevel(logging.INFO) # Set logger to lowest level we care about (INFO)
    logger.handlers = [] # Clear existing handlers if any, to prevent duplication on re-runs in same session

    # --- Console Handler (INFO and above) ---
    console_handler = logging.StreamHandler() # Defaults to sys.stderr
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(levelname)s: %(message)s') # Basic formatter for console
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # --- Main Info Log File Handler (run_YYYYMMDD.txt) ---
    # This handler will capture INFO level and above (including ERROR, WARNING, etc.)
    info_log_filename = datetime.now().strftime(LOG_FILE_FORMAT)
    info_log_filepath = os.path.join(LOG_DIR, info_log_filename)

    info_file_handler = logging.FileHandler(info_log_filepath, encoding='utf-8')
    info_file_handler.setLevel(logging.INFO)
    # No formatter for info_file_handler to log raw LLM responses and other info as is.
    logger.addHandler(info_file_handler)

    # --- Error Log File Handler (error_YYYYMMDD.txt) ---
    # This handler will capture only ERROR level and above.
    error_log_filename = datetime.now().strftime(ERROR_LOG_FILE_FORMAT)
    error_log_filepath = os.path.join(LOG_DIR, error_log_filename)

    error_file_handler = logging.FileHandler(error_log_filepath, encoding='utf-8')
    error_file_handler.setLevel(logging.ERROR)
    error_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(module)s - %(message)s')
    error_file_handler.setFormatter(error_formatter)
    logger.addHandler(error_file_handler)

    # Return the main logger and the INFO file handler (for flushing LLM output primarily)
    # The controller currently uses the file_handler for flushing, so we return info_file_handler.
    return logger, info_file_handler

def get_logger():
    """Returns the global logger. Ensures it's configured if not already."""
    logger = logging.getLogger("autothinker")
    if not logger.handlers: # If called before setup_logger or in a new context where it wasn't set up
        # This might happen if get_logger is called by a module imported before controller calls setup_logger
        # However, controller calls setup_logger in __init__ so this should ideally not be needed.
        # For safety, or if other modules use get_logger independently:
        # return setup_logger()[0] # Return only the logger part
        pass # Assume setup_logger has been called by the controller.
    return logger

# To prevent issues with duplicate handlers if this module is reloaded or setup_logger is called multiple times
# it's good practice to clear handlers at the start of setup_logger if the logger already exists.
# This is now done in setup_logger: logger.handlers = []

# Initialize logger on import (optional, can be called explicitly in main)
# logger, file_handler = setup_logger() # Avoid global state modification on import