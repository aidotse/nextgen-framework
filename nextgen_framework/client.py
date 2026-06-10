"""Functions and abstractions for the client nodes in the FL network."""

import os
import time
from os.path import isdir, isfile
from pathlib import Path

from mlflow.entities.model_registry.model_version import ModelVersion
from mlflow.entities.model_registry.registered_model import RegisteredModel

from nextgen_framework.interfaces import BaseTrainer
from nextgen_framework.mlflow_client import FailsafeMlflowClient
from nextgen_framework.node import Node
from nextgen_framework.utils import download_artifact, get_latest_versions


class Client(Node):
    """
    Abstraction for a client node.

    Make sure to run this having set the right "MLFLOW_TRACKING_URI" and "MLFLOW_TRACKING_TOKEN" env variables.
    """

    def __init__(
        self,
        client_id: int,
        max_iter: None | int,
        download_dir: str | Path,
        timeout: int = 10,
        tracking_uri: str | None = None,
    ) -> None:
        """Initialize client node."""
        if client_id <= 0:
            raise ValueError("ID should be larger than 0.")
        super().__init__(max_iter, Path(download_dir) / str(client_id), timeout)
        self.client_id = client_id
        self.tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") if not tracking_uri else tracking_uri
        tracking_token = os.environ.get("MLFLOW_TRACKING_TOKEN", None)
        if not self.tracking_uri or not tracking_token:
            raise ValueError("Missing either MLFLOW_TRACKING_URI or MLFLOW_TRACKING_TOKEN")
        self.client = FailsafeMlflowClient(tracking_uri=self.tracking_uri)
        # The local model version, e.g. identifier for local training rounds if required.
        self._local_model_version = 0
        self._global_version: int | None = None

    @property
    def is_master(self) -> bool:
        return False

    @property
    def name(self) -> str:
        return f"CLIENT-{self.client_id}"

    def get_global_model(self, model_name: str) -> tuple[Path, int] | None:
        """Waits until the next global model version is available and retrieves it, returning a local path to it."""

        while True:
            # Get the global model from the registry, note it may not yet be available in client is started before
            # the master node.
            try:
                model: RegisteredModel = self.client.get_registered_model(model_name)
                # These are "empty" ModelVersion objects, we need to query the specific version number for the full info
                # NOTE: using 'latest_versions' may be brittle, as what MLFlow traditionally returns is the latest
                # version *for each stage*:
                # https://github.com/mlflow/mlflow/blob/master/mlflow/entities/model_registry/model_version_stages.py
                # However, documentation for Gitlab integration suggests stages are ignored:
                # https://docs.gitlab.com/user/project/ml/experiment_tracking/mlflow_client/#supported-mlflow-client-methods-and-caveats
                latest_versions = model.latest_versions
            except Exception as e:
                self.log_debug(f"Error searching versions for {model_name}: {e}, retrying...")
                time.sleep(self.timeout)
                continue
            if not latest_versions:
                self.log_debug("No model versions found. Waiting...")
                time.sleep(self.timeout)
                continue

            max_global_version, client_ids_at_max_version = get_latest_versions(
                model_name, latest_versions, self.client
            )
            # Check if max version already reached and if so, quit
            if self.max_iter == max_global_version:
                self.log_debug("Reached max version, quitting.")
                return None
            self.log_debug(f"Global version: {max_global_version} with client IDs: {client_ids_at_max_version}")
            # If this client ID can already be found in the list of available models with the highest global version,
            # then we can simply wait until the next round
            if self.client_id in client_ids_at_max_version:
                self.log_debug("Client model already found. Waiting for next round...")
                time.sleep(self.timeout)
                continue
            # Otherwise this client can contribute a model version -> download the global model
            target_global_version = f"{max_global_version}.0.0"
            self.log_debug(f"Found global version for download: {target_global_version}")
            model_download_dir = None
            while True:
                if self.tracking_uri is None:
                    raise ValueError("Tracking URI is not set, cannot download model artifact.")
                model_download_dir = download_artifact(
                    model_name, target_global_version, Path(self.download_dir), self.tracking_uri
                )
                if model_download_dir is None:
                    self.log_debug("Could not download global model, retrying...")
                    time.sleep(self.timeout)
                else:
                    if not (isfile(str(model_download_dir)) or isdir(str(model_download_dir))):
                        raise ValueError(f"Something has gone wrong, cannot find local model at {model_download_dir}")
                    self.log_debug(f"Downloaded global model to path: {model_download_dir}")
                    self._global_version = max_global_version
                    return model_download_dir, max_global_version

    def train(self, model_path: Path, trainer: BaseTrainer) -> Path:
        """Train model located at `model_path` on local data, output new model."""
        self._local_model_version = self._local_model_version + 1
        training_version = f"{self._global_version}.{self.client_id}.{self._local_model_version}"
        output_path = trainer.train(model_path, training_version)
        self.log_debug(f"Training complete, new local version: {self._local_model_version} at path {model_path}")
        return output_path

    def push_to_global_model(self, model_name: str, model_path: Path, global_version: int) -> None:
        """Create a new model version for the given model name and push the model at model_path to that version."""
        version_tag = f"{global_version}.{self.client_id}.{self._local_model_version}"
        self.log_debug(f"Pushing local model version {version_tag}")
        mv: ModelVersion = self.client.create_model_version(
            model_name, source="", description="", tags={"gitlab.version": version_tag}
        )
        self.client.log_artifact(mv.run_id, str(model_path), artifact_path="")
        # Reset local model version after submitting to master node
        self._local_model_version = 0

    def run(self, model_name: str, trainer: BaseTrainer) -> None:
        """Run the client loop: get global model, train locally, and push to global model."""
        while True:
            # Get the latest global model, if max version reached quit loop
            global_model_info = self.get_global_model(model_name)
            if global_model_info is None:
                break
            global_model_path, global_version = global_model_info
            # Train the model locally
            trained_model_path = self.train(global_model_path, trainer)
            # Push the trained model to the global model registry
            self.push_to_global_model(model_name, trained_model_path, global_version)
