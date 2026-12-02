# Agentic Chatbot: CI/CD Deployment on AWS with GitHub Actions

A Streamlit chatbot powered with LangGraph, with tool use, conversation memory, and PDF retrieval.

## Project structure

```text
.
├── app.py             # Streamlit user interface; run this to start the app
├── backend.py         # LangGraph chatbot, tools, and PDF retrieval
├── main.py            # Minimal Python entry point
├── pyproject.toml     # Project metadata and dependencies
├── uv.lock            # Locked Python dependencies
├── .python-version    # Preferred Python version
├── .gitignore
├── LICENSE
└── README.md
```

## Run locally

The project requires Python 3.12 or later. Install the project dependencies, add the required API keys to a local `.env` file, then start Streamlit:

```bash
uv sync
uv run streamlit run app.py
```

Do not commit `.env` or put API keys directly in source code.

## Deploy to AWS EC2 with GitHub Actions

The deployment flow is:

1. Build a Docker image from the project.
2. Push the image to Docker Hub.
3. Run a GitHub Actions self-hosted runner on an Ubuntu EC2 instance.
4. Have the workflow pull the published image on that instance.
5. Run the container and publish Streamlit on port `8501`.

> **Repository prerequisites:** This repository does not currently include a `Dockerfile` or a GitHub Actions workflow. Add these before expecting a workflow to build, publish, and deploy the app. The image should start `app.py` with Streamlit bound to `0.0.0.0` (for example, `streamlit run app.py --server.address=0.0.0.0`) and the workflow must pass the application environment variables to the running container.

### 1. Create an AWS account and IAM access

Sign in to the AWS console. If your workflow needs to call AWS APIs, create an IAM identity with only the permissions it needs; avoid broad permissions such as `AmazonEC2FullAccess` when narrower permissions will work. Prefer short-lived credentials or an EC2 instance role over long-lived access keys.

For a self-hosted runner deployed directly on EC2, the runner itself does not need AWS access keys just to pull a Docker Hub image and run a container.

### 2. Launch an Ubuntu EC2 instance

Create an Ubuntu EC2 instance for the runner. In its security group, allow inbound TCP port `8501` only from the client IP ranges that need to access the app. Also allow SSH only from trusted administrator IP addresses.

### 3. Install Docker on EC2

Connect to the instance over SSH and install Docker:

```bash
sudo apt-get update -y
sudo apt-get upgrade -y
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker ubuntu
```

Log out and reconnect for the group change to take effect. Verify Docker is available:

```bash
docker --version
```

### 4. Configure the EC2 instance as a self-hosted runner

In the GitHub repository, open **Settings → Actions → Runners → New self-hosted runner**, select Linux, and follow the displayed instructions on the EC2 instance. Use the commands and registration token shown by GitHub; runner tokens are temporary and should not be committed or saved as repository secrets.

Only run trusted workflows on this runner. A workflow running on a self-hosted runner can execute commands on the EC2 host.

### 5. Add GitHub Actions secrets

In **Settings → Secrets and variables → Actions**, add the secrets and variables used by your workflow. Use repository secrets for credentials and API keys; do not put their actual values in this README.

| Name | Type | Example / purpose |
| --- | --- | --- |
| `REGISTRY` | Variable | `docker.io` |
| `DOCKER_USERNAME` | Secret | Your Docker Hub username |
| `DOCKER_PASSWORD` | Secret | A Docker Hub access token |
| `IMAGE_NAME` | Variable | `agentic-chatbot` |
| `OPENAI_API_KEY` | Secret | OpenAI API key |
| `TAVILY_API_KEY` | Secret | Tavily API key |
| `OPENWEATHER_API_KEY` | Secret | OpenWeather API key, if used by the app |
| `GOOGLE_API_KEY` | Secret | Google API key, if used by the app |
| `LANGSMITH_TRACING` | Variable | `true` or `false` |
| `LANGSMITH_ENDPOINT` | Variable | `https://api.smith.langchain.com` |
| `LANGSMITH_API_KEY` | Secret | LangSmith API key |
| `LANGSMITH_PROJECT` | Variable | `agentic-chatbot-project` |

Add `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_REGION` only if your workflow calls AWS APIs. Do not grant broad AWS permissions just to deploy a container on the EC2 runner.

### 6. Build, publish, and run the image

Configure the GitHub Actions workflow to build the Docker image, authenticate to Docker Hub using the Docker Hub secrets, and push the image using the configured registry and image name. On the EC2 runner, the deployment step should pull that image and start it with the application's required environment variables and port mapping:

```bash
docker pull docker.io/<docker-hub-username>/agentic-chatbot:latest
docker run -d \
  --name agentic-chatbot \
  --restart unless-stopped \
  -p 8501:8501 \
  -e OPENAI_API_KEY \
  -e TAVILY_API_KEY \
  -e OPENWEATHER_API_KEY \
  -e GOOGLE_API_KEY \
  -e LANGSMITH_TRACING \
  -e LANGSMITH_ENDPOINT \
  -e LANGSMITH_API_KEY \
  -e LANGSMITH_PROJECT \
  docker.io/<docker-hub-username>/agentic-chatbot:latest
```

The workflow must make the configured environment variables available to the `docker run` process on the runner. If replacing an existing deployment, stop and remove the old container before starting the new one. Do not expose port `8501` publicly unless that is intentional; use a reverse proxy and HTTPS for a production deployment.
