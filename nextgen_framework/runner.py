import sys
from pathlib import Path
from typing import Any

from coolname import generate_slug
from hydra.utils import instantiate
from loguru import logger as cli_logger
from omegaconf import DictConfig, open_dict

from nextgen_framework.interfaces import TrainerArgs


class FrameworkRunner:
    """Class to run the NextGenFramework in either master or client mode."""

    def run(self, cfg: DictConfig, logger: None | Any, tracking_uri: str) -> None:
        """Start a master or set of client nodes."""

        with open_dict(cfg):
            # Log the CLI call that resulted in the current configuration in the config itself
            cfg.cli_call = " ".join(sys.argv)
            # Set a name for this run, if not given by the user
            cfg.run_name = generate_slug(2) if not cfg.run_name else cfg.run_name

        cli_logger.bind(source="RUNNER").info(f"Config: {cfg}")
        self.cfg = cfg

        cli_logger.bind(source="RUNNER").info(f"Starting FL run with model name: {cfg.run_name}")
        download_dir = Path(f"{cfg.output_dir}/{cfg.run_name}")
        node = instantiate(cfg.framework.node, download_dir=download_dir, tracking_uri=tracking_uri, _convert_="all")
        trainer = instantiate(cfg.nextgen_trainer, cfg=TrainerArgs(self.cfg), node=node, logger=logger, _convert_="all")

        try:
            node.run(cfg.run_name, trainer=trainer)
        except Exception as e:
            cli_logger.bind(source="RUNNER").error(f"Node run failed: {e}")
            raise e

        cli_logger.bind(source="RUNNER").info("--- Framework Run Finished ---")
