FROM python:3.11-slim

# Copy the uv binary from the official image (pin a version for reproducibility)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Prevent Python cache files, enable immediate logs, and skip uv's cache
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1

WORKDIR /app

# build-essential supports packages that require compilation
# libgomp1 is commonly required by faiss-cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first for Docker build caching
COPY pyproject.toml uv.lock ./

# Install dependencies only (not the project itself)
RUN uv sync --locked --no-install-project --no-dev

# Copy the complete project
COPY . .

# Install the project
RUN uv sync --locked --no-dev

# Use the virtual environment created by uv
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8501

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]