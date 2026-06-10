"""Script that sets up a sample model with some versions, and tests pushing and pulling artifacts from them."""

import datetime
import os
from collections.abc import Generator
from pathlib import Path

import pytest
from coolname import generate_slug
from loguru import logger
from mlflow import MlflowClient
from mlflow.entities.model_registry.model_version import ModelVersion
from mlflow.entities.model_registry.registered_model import RegisteredModel

from nextgen_framework.utils import delete_packages_by_name, download_artifact

# Setup authentication. Set MLFLOW_TRACKING_TOKEN in .bashrc to token with personal, project, or group access
# with at least the Developer role and the api scope.
os.environ["MLFLOW_TRACKING_URI"] = "https://gitlab.mgmt.ai.se/api/v4/projects/63/ml/mlflow/"


@pytest.fixture
def test_file(tmp_path) -> Generator:
    """Create a simple .txt file artifact that we want to push and later retrieve."""
    sample_file_path = tmp_path / "sample.txt"
    timestamp = datetime.datetime.now().isoformat()
    sample_content = f"This is a sample file for testing. Timestamp: {timestamp}"
    with open(sample_file_path, "w") as f:
        f.write(sample_content)
    yield Path(sample_file_path), sample_content


@pytest.fixture
def client() -> MlflowClient:
    """The MLFlow client instance."""
    return MlflowClient()


@pytest.fixture
def registered_model(client) -> Generator[RegisteredModel, str]:
    """Create a model on the model registry."""
    model_name = f"pytest-{generate_slug(2)}"
    logger.debug(f"Running test for: {model_name}")
    # Register model
    model: RegisteredModel = client.create_registered_model(model_name, description="Sample description")
    yield model, model_name
    # TODO
    # This looks like an MLFlow bug, returns 400 for some reason. Will only delete a model with no versions
    # Need to manually clean up models from the registry in the meantime...
    # client.delete_registered_model(model_name)
    delete_packages_by_name(model_name, os.environ.get("GITLAB_TOKEN"))


def test_model_registry(client, registered_model, test_file, tmp_path) -> None:
    assert "MLFLOW_TRACKING_URI" in os.environ
    assert "MLFLOW_TRACKING_TOKEN" in os.environ
    assert "GITLAB_TOKEN" in os.environ
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    # Add some sample versions to model
    model, model_name = registered_model
    v1: ModelVersion = client.create_model_version(
        model_name, source="", description="v0.0.0", tags={"gitlab.version": "0.0.0"}
    )
    v2: ModelVersion = client.create_model_version(
        model_name, source="", description="v0.0.1", tags={"gitlab.version": "0.0.1"}
    )

    # Push artifacts to versions
    test_file_path, test_file_content = test_file
    client.log_artifact(v1.run_id, str(test_file_path), artifact_path="")
    client.log_artifact(v2.run_id, str(test_file_path), artifact_path="")

    # Fetching model and its versions, and their artifacts
    _ = client.get_registered_model(model_name)

    artifacts = []
    for model_version in model.latest_versions:
        mv = client.get_model_version(model_name, version=model_version.version)
        if not mv.aliases:
            raise ValueError("Expected version number but didnt find any.")
        file_path = Path(tmp_path) / mv.aliases[0]
        os.makedirs(file_path, exist_ok=True)
        output_dir = download_artifact(model_name, mv.aliases[0], file_path, tracking_uri)
        output_path = output_dir / test_file_path.name
        logger.debug(f"Downloaded file at {output_path}")
        artifacts.append(output_path)

    # Verify the contents of the downloaded files
    for artifact_path in artifacts:
        with open(artifact_path) as f:
            downloaded_content = f.read()
            assert downloaded_content == test_file_content, (
                "The content of the downloaded file does not match the original."
            )
