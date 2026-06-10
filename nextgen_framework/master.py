"""Functions and abstractions for the master node, to run FL across a set of client nodes."""

import os
import time
from pathlib import Path

import mlflow
from coolname import generate_slug
from mlflow.entities.model_registry.model_version import ModelVersion
from mlflow.entities.model_registry.registered_model import RegisteredModel

from nextgen_framework.interfaces import BaseTrainer
from nextgen_framework.mlflow_client import FailsafeMlflowClient
from nextgen_framework.node import Node
from nextgen_framework.utils import download_artifact, get_latest_versions


class Master(Node):
    """
    Abstraction for the master node.

    Make sure to run this having set the right "MLFLOW_TRACKING_URI" and "MLFLOW_TRACKING_TOKEN" env variables.
    """

    def __init__(
        self,
        num_clients: int,
        max_iter: None | int,
        download_dir: str | Path,
        timeout: int = 10,
        eval_batch_size: int = 128,
        tracking_uri: str | None = None,
        tracking_token: str | None = None,
    ) -> None:
        """Initialize the master node.

        Params:
        num_clients - the number of clients in the FL network.
        max_iter - how many rounds of learning to go for. Set to None to go indefinitely.
        """
        super().__init__(max_iter, Path(download_dir) / "master", timeout)
        self.tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") if not tracking_uri else tracking_uri
        tracking_token = os.environ.get("MLFLOW_TRACKING_TOKEN", None)
        if not self.tracking_uri or not tracking_token:
            raise ValueError("Missing either MLFLOW_TRACKING_URI or MLFLOW_TRACKING_TOKEN")
        self.client = FailsafeMlflowClient(tracking_uri=self.tracking_uri)
        self._current_master_version = 0
        self.num_clients = num_clients
        self.eval_batch_size = eval_batch_size

    @property
    def is_master(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return "MASTER"

    def setup_model(self, model_name: None | str, trainer: BaseTrainer) -> str:
        """
        Continues or starts a new FL run based on whether the model name exists or not.
        Returns the name of the latest global model.
        """
        model_name = generate_slug(2) if model_name is None else model_name
        try:
            model: RegisteredModel = self.client.get_registered_model(model_name)
            # These are "empty" ModelVersion objects, we need to query the specific version number for the full info
            # NOTE: using 'latest_versions' may be brittle, as what MLFlow traditionally returns is the latest
            # version *for each stage*:
            # https://github.com/mlflow/mlflow/blob/master/mlflow/entities/model_registry/model_version_stages.py
            # However, documentation for Gitlab integration suggests stages are ignored:
            # https://docs.gitlab.com/user/project/ml/experiment_tracking/mlflow_client/#supported-mlflow-client-methods-and-caveats
            latest_versions = model.latest_versions
        except mlflow.exceptions.RestException as e:
            # New FL run if model does not exist
            if "RESOURCE_DOES_NOT_EXIST" in str(e):
                self.log_debug(f"Could not find {model_name}: {e}, starting new FL run.")
                # The trainer creates and gives us the initial model path
                artifact_path: Path = trainer.setup()
                _ = self.client.create_registered_model(model_name)
                self.log_debug(f"Registered model: {model_name}")
                self.push_global_model(model_name, Path(artifact_path))
                return model_name
            else:
                self.log_error(f"Unrecoverable MLflow REST error while checking for model {model_name}: {e}")
                raise e

        # Otherwise model exists, continue from latest version
        if not latest_versions:
            raise ValueError(f"No versions found for model {model_name}.")

        max_global_version, client_ids_at_max_version = get_latest_versions(model_name, latest_versions, self.client)
        self.log_debug(f"Global version: {max_global_version} with client IDs: {client_ids_at_max_version}")
        self._current_master_version = max_global_version
        return model_name

    def get_client_models(self, model_name: str) -> list[Path]:
        """
        Query the model registry, looking for whether all client models for the current iteration are available.
        If so, downloads them and returns their local paths.
        """
        while True:
            model: RegisteredModel = self.client.get_registered_model(model_name)
            model_versions = []
            self.log_debug(
                f"Fetching model {model_name} with versions {[latest.version for latest in model.latest_versions]}"
            )
            for model_version in model.latest_versions:
                mv = self.client.get_model_version(model_name, version=model_version.version)
                if not mv.aliases:
                    raise ValueError("Expected version number but didnt find any.")
                if len(mv.aliases) > 1:
                    raise ValueError(f"Expected a single alias, got {mv.aliases}")
                model_versions.append(mv.aliases[0])
            # Get model versions for the current master version
            filtered_versions = [mv for mv in model_versions if int(mv.split(".")[0]) == self._current_master_version]
            self.log_debug(f"Current version: {self._current_master_version}")
            self.log_debug(f"Model versions for current master version: {filtered_versions}")
            # Get available client ids in this subset, check that each client is represented at least once.
            # By convention all client IDs should be > 0
            client_ids = [mv.split(".")[1] for mv in filtered_versions if int(mv.split(".")[1]) > 0]
            self.log_debug(f"Found {len(client_ids)} versions with client IDs: {set(client_ids)}")
            if len(set(client_ids)) == self.num_clients:
                # Now for each client, get the model with the highest version available, i.e. 0.1.1 < 0.1.2
                client_models = {}
                for client_id in set(client_ids):
                    client_versions = [mv for mv in filtered_versions if mv.split(".")[1] == client_id]
                    client_models[client_id] = max(client_versions, key=lambda cv: int(cv.split(".")[2]))
                self.log_debug(f"Using client versions: {client_models}")
                # Download the models with the highest version number for each client
                local_paths = []
                for client_id, version in client_models.items():
                    mv = self.client.get_model_version(model_name, version=version)
                    if not version == mv.aliases[0]:
                        raise ValueError(
                            f"Model versions dont match, something has gone wrong: {version} vs. {mv.aliases[0]}"
                        )
                    local_path = None
                    while local_path is None:
                        if self.tracking_uri is None:
                            raise ValueError("Tracking URI is not set, cannot download model artifact.")
                        local_path = download_artifact(
                            model_name, version, self.download_dir / f"client_{client_id}", self.tracking_uri
                        )
                        if local_path is not None:
                            self.log_debug(f"Downloaded client model v{version} to path: {local_path}")
                            local_paths.append(Path(local_path))
                            break
                        self.log_debug(f"Found model version {version} but nothing to download, retrying...")
                        time.sleep(self.timeout)
                return local_paths
            # Retry fetching model and versions after N seconds
            self.log_debug(
                f"Not all clients finished: found {len(set(client_ids))} but expected {self.num_clients}, retrying..."
            )
            time.sleep(self.timeout)

    def reduce_models(self, model_paths: list[Path], trainer: BaseTrainer) -> Path:
        """Aggregate client models and produce a new global model version"""
        self._current_master_version = self._current_master_version + 1
        global_version = f"{self._current_master_version}.0.0"
        output_path = trainer.reduce_models(model_paths, global_version)
        self.log_debug(f"Reduced client models, new global version: {self._current_master_version}")
        return output_path

    def eval_model(self, model_path: Path, trainer: BaseTrainer) -> None:
        """Run model evaluation"""
        global_version = f"{self._current_master_version}.0.0"
        self.log_debug(f"Running evaluation for model version: {global_version}")
        trainer.eval_model(model_path, global_version)

    def push_global_model(self, model_name: str, model_path: Path) -> None:
        """Push the current version of the global model to the model registry."""
        version_tag = f"{self._current_master_version}.0.0"
        # Make sure to set the tags with the 'gitlab.version', we use this to identify versions later.
        mv: ModelVersion = self.client.create_model_version(
            model_name, source="", description=f"v{version_tag}", tags={"gitlab.version": version_tag}
        )
        self.log_debug(f"Created version tag: {version_tag}")
        self.client.log_artifact(mv.run_id, str(model_path), artifact_path="")
        self.log_debug(f"Pushed global model at path {model_path} with version tag {version_tag}")

    def run(self, model_name: None | str, trainer: BaseTrainer) -> None:
        """Run the federated learning process."""
        model_name = self.setup_model(model_name, trainer)
        while True:
            client_model_paths = self.get_client_models(model_name)
            global_model_path = self.reduce_models(client_model_paths, trainer)
            self.eval_model(global_model_path, trainer)
            self.push_global_model(model_name, global_model_path)
            if self._current_master_version == self.max_iter:
                self.log_debug(f"Reached maximum iterations: {self.max_iter}")
                break
