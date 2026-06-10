"""A wrapper for MlflowClient, adding some failsafe mechanisms"""

import time
from functools import partial

import mlflow
import requests
from loguru import logger as cli_logger
from mlflow import MlflowClient


class FailsafeMlflowClient:
    def __init__(self, max_retries=8, *args, **kwargs):
        self.max_retries = max_retries
        self._init_args = args
        self._init_kwargs = kwargs
        self.client = MlflowClient(*self._init_args, **self._init_kwargs)

    def _retry(self, func, *args, **kwargs):
        for idx in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except (mlflow.exceptions.MlflowException, requests.exceptions.ConnectionError) as e:
                if isinstance(e, mlflow.exceptions.RestException):
                    status_code = e.get_http_status_code()
                    if status_code and 400 <= status_code < 500 and status_code != 408:
                        cli_logger.bind(source="FailsafeClient").error(f"Encountered a non-retryable client error: {e}")
                        raise  # Fail immediately on non-retryable errors.

                cli_logger.bind(source="FailsafeClient").error(
                    f"MLFlowClient connection error for function {func.__name__}: {e}"
                )
                if idx == self.max_retries - 1:
                    raise
                retry_delay = 2**idx
                cli_logger.bind(source="FailsafeClient").info(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                # Re-initialize the client to hopefully deal with any stale connection issues
                # Only works because the client is stateless.
                self.client = MlflowClient(*self._init_args, **self._init_kwargs)
        raise RuntimeError("MLFlowClient: max retries exceeded")

    def __getattr__(self, name):
        "Dynamically intercepts attribute access."
        # Get the attribute (e.g., the 'create_registered_model' method) from the real client.
        attr = getattr(self.client, name)

        # If the attribute is a method that can be called...
        if callable(attr):
            # ...return a new function that wraps the original method ('attr')
            # inside our retry logic. 'partial' is used here to create this new
            # function cleanly.
            return partial(self._retry, attr)

        # If it's not a method (e.g., a property), just return it directly.
        return attr
