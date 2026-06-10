# NextGenFramework
Use this repo to setup the different services and components in the distributed learning architecture for the NextGen project.

This repo was created using the [PyMaxQ template](https://gitlab.mgmt.ai.se/dev-tools/pymaxq), please refer to the documentation there for in-depth explanations on the tooling system.

## Intended Use

The idea behind this project is to wrap your model training logic in an enterprise-grade distributed training setup. The focus is platform independence and security; the project is built around a "blackboard pattern" using a central model repository like Gitlab to do this in a way that is completely agnostic to what is being trained.

For more instructions on how to use this framework in your own project, see [Usage](usage.md).
For a comparison to the well-known [Flower](https://flower.ai/) framework, see [Vs. Flower](flower.md).

## Development

This project uses `uv` for Python dependency management and requires access to our private GitLab package registry.

### 1. Install `uv`

If you don't have `uv` installed locally, install it via curl (macOS/Linux):

```bash
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
```

*(For Windows or other methods, see the [official uv docs](https://docs.astral.sh/uv/getting-started/installation/)).*

### 2. Authenticate with the Private Registry

You need a GitLab Personal Access Token (PAT) with at least `read_api` access.

Create a `.env` file in the root of the project (this file is git-ignored) and add your credentials:

```env
UV_INDEX_NEXTGEN_USERNAME=your_gitlab_username
UV_INDEX_NEXTGEN_PASSWORD=your_personal_access_token
```

### 3. Sync the Environment

Source your environment variables and let `uv` build your local `.venv`. To ensure you have all the tools needed for local development (including testing and linting), you can sync with the `dev` group explicitly:
```bash
source .env
uv sync --group dev
```
*(Note: `uv sync` automatically creates the `.venv` folder and installs the project in editable mode).*

### 4. Activate the Virtual Environment

Activate the environment to start using the installed tools (or alternatively, use `uv run...`)

```bash
source .venv/bin/activate
```

### 5. Install the Task Runner (optional but recommended)

We use `poethepoet` for running project tasks (like bumping versions or running tests). You can install it globally via `uv` so it's always available in your CLI, independently of whether the rest of dependencies are installed:

```bash
uv tool install poethepoet
```
You can now run tasks simply by typing `poe <task_name>` (e.g., `poe test`). The list of all runnable tasks are contained in the `pyproject.toml` file.

### 6. Install pre-commit hooks

Make sure pre-commit hooks are installed before committing anything.

```bash
uv run pre-commit install
```

### 7. Unit testing

Some unit tests are designed to test the connection to a Gitlab instance. Therefore, first set (or add to the local `.env` file, see above) the following environment variables:

- `MLFLOW_TRACKING_URL` - The URL to the Gitlab repo to use. This is where the clients will pull and push models from. For example:  `https://gitlab.mgmt.ai.se/api/v4/projects/<PROJECT_ID>/ml/mlflow/`. You can find your project ID in the main page of your repo. You can find the models from the run below under `Deploy -> Model Registry`.

- `MLFLOW_TRACKING_TOKEN` - an access token created for the repository in question with `api` scope and with at least a `Developer` role.

*Note that the variables above don't necessarily need to point to this particular repo.*

To run all tests in `tests/`:

```bash
uv run poe test
```

Please note that each time you run this there may be new models / experiments / runs created in the repo's model registry. Please clean up after yourself.

## Documentation and Usage

For an explanation of the basic design concepts of this framework, how to use it in your project, and other considerations, see [the official documentation here](https://aidotse.github.io/nextgen-report/#the-nextgen-framework-the-engineering-solution)
