"""Module for general utilities."""

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import mlflow
import requests
from loguru import logger
from mlflow.entities.model_registry.model_version import ModelVersion
from mlflow.tracking.artifact_utils import _download_artifact_from_uri

from nextgen_framework.mlflow_client import FailsafeMlflowClient


@contextmanager
def temporary_tracking_uri(uri: str):
    """
    Temporarily switches the global MLflow tracking URI to the target URI,
    then restores the original URI (or unsets it) afterwards.

    Crucial for MLflow < 3.0 where download_artifacts doesn't accept a URI arg.
    """
    original_uri = mlflow.get_tracking_uri()

    # Switch to the target (GitLab)
    mlflow.set_tracking_uri(uri)
    try:
        yield
    finally:
        # Restore the original (e.g. /mlruns)
        mlflow.set_tracking_uri(original_uri)


def get_project_id() -> str:
    """Return the project ID by parsing the required env variable MLFLOW_TRACKING_URI."""
    mlflow_tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    if mlflow_tracking_uri is None:
        raise ValueError("MLFLOW_TRACKING_URI is not set.")
    match = re.search(r"/projects/(\d+)/", mlflow_tracking_uri)
    if match:
        return match.group(1)
    else:
        raise ValueError("Project ID not found in MLFLOW_TRACKING_URI.")


def download_artifact(model_name: str, model_version: str, download_dir: Path, tracking_uri: str) -> Path | None:
    """
    Downloads a model artifact and returns the full path to the downloaded file.

    This version works around servers (like some GitLab versions) that don't support
    the `artifacts/list` API endpoint. It does this by downloading the artifact
    to a temporary directory first to "discover" its filename, and then moving it
    to the final destination.
    """
    download_dir.mkdir(parents=True, exist_ok=True)

    # Use a temporary directory to isolate the download.
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            # Download the artifact(s) into the empty temporary directory.
            logger.bind(source="UTILS").debug(f"Downloading {model_name} v{model_version} to temp dir: {tmpdir}")

            # NOTE: Issue: Mlflow versions compatible with (current) Gitlab don't support a `tracking_uri` argument to
            # _download_artifact_from_uri. This change was introduced in Mlflow v3.1.2. So, here we simply switch
            # the global tracking URI. Not ideal, but works as long as we don't have multi-threaded artifact downloads
            with temporary_tracking_uri(tracking_uri):
                _download_artifact_from_uri(artifact_uri=f"models:/{model_name}/{model_version}", output_path=tmpdir)
            # Discover the filename by listing the contents of the temp directory.
            downloaded_items = os.listdir(tmpdir)
            if not downloaded_items:
                logger.bind(source="UTILS").error("Artifact download succeeded, but the temporary directory is empty.")
                return None

            # For simplicity, we assume a single artifact (file or directory).
            # If multiple are present, we might need more complex logic.
            if len(downloaded_items) > 1:
                logger.bind(source="UTILS").warning(
                    f"Multiple artifacts found for {model_name} v{model_version}. Using the directory."
                )
                # In this case, the artifact is the whole directory. We move the contents.
                for item in downloaded_items:
                    shutil.move(os.path.join(tmpdir, item), download_dir)
                return download_dir

            artifact_name = downloaded_items[0]
            source_path = Path(tmpdir) / artifact_name
            destination_path = download_dir / artifact_name

            # 3. Move the discovered artifact from the temp dir to the final destination.
            logger.bind(source="UTILS").debug(f"Discovered artifact '{artifact_name}'. Moving to {destination_path}")
            shutil.move(str(source_path), str(destination_path))

            return destination_path

        except Exception as e:
            logger.bind(source="UTILS").error(f"Artifact download or discovery failed: {e}")
            return None


def get_package_ids_by_name(package_name, gitlab_token=None) -> list[int]:
    """
    Retrieves package IDs from a GitLab project by package name using the Packages API.

    Args:
        package_name: The name of the package to search for.
        gitlab_token (optional): A GitLab private token with read_api or read_package_registry scope.
            If None, tries to use GITLAB_TOKEN environment variable.

    Returns:
        A list of package IDs matching the given name, or an empty list if no matches are found or an error occurs.
        Returns None if the private token is not provided via argument or environment variable.
    """

    if gitlab_token is None:
        gitlab_token = os.environ.get("GITLAB_TOKEN")
        if gitlab_token is None:
            raise ValueError(
                (
                    "Error: Private token is required",
                    "Please provide it as an argument or set the GITLAB_TOKEN environment variable.",
                )
            )

    headers = {"PRIVATE-TOKEN": gitlab_token}
    url = f"https://gitlab.mgmt.ai.se/api/v4/projects/{get_project_id()}/packages"
    package_ids = []

    try:
        while url:  # Handle pagination
            response = requests.get(url, headers=headers, timeout=20)
            response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)
            packages = response.json()

            for package in packages:
                if package.get("name") == package_name:  # Use .get to handle missing keys gracefully
                    package_ids.append(package.get("id"))

            url = response.links.get("next", {}).get("url")  # Get the URL for the next page, if it exists

    except requests.exceptions.RequestException as e:
        raise ValueError(f"Error: {e}") from e
    except (KeyError, AttributeError) as e:  # Handle potential issues with missing keys in JSON response
        raise ValueError(
            f"Error parsing JSON response: {e}.  Check if the GitLab API response format has changed."
        ) from e

    return package_ids


def delete_packages_by_name(package_name, gitlab_token=None) -> None:
    """
    Deletes a package from a GitLab project using the Packages API.

    Args:
        package_name: The name of the package to delete.
            Multiple versions of a model will share the same name, but have different IDs.
        gitlab_token (optional): A GitLab private token with write_package_registry scope.
            If None, tries to use GITLAB_TOKEN environment variable.

    Returns:
        True if the package was successfully deleted, False otherwise.
        Returns None if the private token is not provided via argument or environment variable.
    """

    if gitlab_token is None:
        gitlab_token = os.environ.get("GITLAB_TOKEN")
        if gitlab_token is None:
            raise ValueError(
                "Error: Private token is required. \
                Please provide it as an argument or set the GITLAB_TOKEN environment variable."
            )

    headers = {"PRIVATE-TOKEN": gitlab_token}
    base_url = f"https://gitlab.mgmt.ai.se/api/v4/projects/{get_project_id()}/packages"
    package_ids = get_package_ids_by_name(package_name, gitlab_token)

    for package_id in package_ids:
        try:
            response = requests.delete(f"{base_url}/{package_id}", headers=headers, timeout=20)
            response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)

            if response.status_code == 204:  # 204 No Content indicates successful deletion
                logger.debug(f"[204]: Deleted package id {package_id}")
            else:
                logger.debug(f"Unexpected status code: {response.status_code}")  # Handle other successful status codes
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Error deleting package: {e}") from e


def get_latest_versions(
    model_name: str, versions: list[ModelVersion], client: FailsafeMlflowClient
) -> tuple[int, list[int]]:
    """
    Given a list of ModelVersion objects, sanity-checks the version numbersn against versions tags written as tags,
    and returns the highest  global model version, and for that version, the list of client IDs for that global version
    (i.e. the clients that have already contributed their model for that round)

    Args:
        model_name: The name of the model in the MLflow registry to check
        versions: A list of version strings, e.g. ['0.0.0', '0.1.0', '1.0.0'].
        client: An instance of FailsafeMlflowClient to interact with MLflow.
    """
    # Sanity check: make sure that the version numbers and tags are aligned, since we always push model tags
    # that contain the version string as well.
    all_tags = []
    for mv in versions:
        detailed_mv = client.get_model_version(model_name, mv.version)
        tag = detailed_mv.tags["gitlab.version"]
        # Not expecting this to happen, will have to debug semantics more closely if it does
        if not tag or not (tag == detailed_mv.aliases[0]) or not (tag == mv.version):
            raise ValueError(
                f"Version tag mismatch for model {model_name} v{mv.version}: "
                f"tag='{tag}' vs aliases='{mv.aliases}' vs. version='{mv.version}'"
            )
        all_tags.append(tag)

    # Find the highest major version number among all versions
    global_versions = [int(tag.split(".")[0]) for tag in all_tags]
    max_global_version = max(global_versions)
    # Sanity check: we should be able to find the "base" global model for this version
    target_global_version = f"{max_global_version}.0.0"
    if target_global_version not in all_tags:
        raise ValueError(f"Missing version {target_global_version} in tags: {all_tags}")
    max_global_version_idx = [i for i, v in enumerate(global_versions) if v == max_global_version]
    client_ids = [int(tag.split(".")[1]) for tag in all_tags]
    client_ids_at_max_version = [client_ids[i] for i in max_global_version_idx]
    return max_global_version, client_ids_at_max_version
