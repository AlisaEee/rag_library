import sys
import logging
from loguru import logger

logging.getLogger("ragas").setLevel(logging.WARNING)
logging.getLogger("datasets").setLevel(logging.WARNING)
logger.remove()

logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <white>{message}</white>",
    level="INFO",
    colorize=True
)