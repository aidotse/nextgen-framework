from abc import ABC, abstractmethod
from pathlib import Path

from loguru import logger


class Node(ABC):
    """Abstraction for node in NextGenFramework."""

    def __init__(self, max_iter: None | int, download_dir: str | Path, timeout: int = 10) -> None:
        self.max_iter = max_iter
        self.download_dir = Path(download_dir)
        self.timeout = timeout

    @property
    @abstractmethod
    def is_master(self) -> bool:
        """Returns True if this is the master node, False if this is a client node."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Get a string representing this node for logging purposes."""

    def log_debug(self, message, **kwargs):
        logger.bind(source=self.name).debug(message, **kwargs)

    def log_error(self, message, **kwargs):
        logger.bind(source=self.name).error(message, **kwargs)
