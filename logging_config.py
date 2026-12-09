import logging
import os
from datetime import datetime

def setup_logging(log_dir='logs', level=logging.INFO):
    """
    Setup structured logging for the fraud detection project.
    Creates logs directory and configures console + file handlers.
    """
    # Create logs dir
    os.makedirs(log_dir, exist_ok=True)
    
    # Log file name with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'fraud_detection_{timestamp}.log')
    
    # Root logger
    logging.root.setLevel(level)
    
    # Console handler (color if terminal supports)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_formatter)
    logging.root.addHandler(console_handler)
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s\n'
        '%(funcName)s:%(lineno)d\n%(message)s\n'
        '---',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    logging.root.addHandler(file_handler)
    
    # Named loggers for modules
    loggers = {
        'api': logging.getLogger('api'),
        'train': logging.getLogger('train'),
        'predict': logging.getLogger('predict'),
        'test': logging.getLogger('test'),
        'eval': logging.getLogger('eval')
    }
    
    return loggers, log_file

# Auto-setup on import (optional)
if __name__ != '__main__':
    setup_logging()

