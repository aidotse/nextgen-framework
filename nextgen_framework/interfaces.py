from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from nextgen_framework.node import Node


class TrainerArgs:
    """Arguments for the Trainer. A wrapper over a DictConfig, to make sure Hydra doesnt
    automatically try to convert them as well, which can lead to recursive dependencies."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

    def get(self) -> DictConfig:
        return self.cfg


class BaseTrainer(ABC):
    """
    Base class for all trainers in the NextGen framework.

    Gets created when a node (server or client) starts up, and then is passed to that node.
    This means: we can communicate state between the init method and the other methods,
    but these methods cannot communicate state with each other, which is why the model / training
    state has to be saved and loaded from disk. Any logging also happens on the per-node level.
    """

    def __init__(self, cfg: TrainerArgs, node: Node, logger: Any) -> None:
        self.cfg = cfg.get()
        self.node = node
        self.logger = logger

    @property
    def source_str(self) -> str:
        """Get a string representing the node this trainer is training for logging purposes."""
        return f"TRAINER-{self.node.name}"

    @abstractmethod
    def setup(self) -> Path:
        """
        Set up the trainer environment. Runs on the master node.
        Returns a Path to the artifact / model to start training on.
        """

    @abstractmethod
    def train(self, model_path: Path, version: str) -> Path:
        """Train the model at the given path and return the path to the trained model. Runs on the client."""

    @abstractmethod
    def reduce_models(self, model_paths: list[Path], version: str) -> Path:
        """Reduce the given models and return the path to the reduced model. Runs on the master."""

    @abstractmethod
    def eval_model(self, model_path: Path, version: str) -> None:
        """Evaluate the model with given version at the given model path"""
