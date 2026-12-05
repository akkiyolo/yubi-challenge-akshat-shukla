# Reproducible image: base images pinned by tag AND digest, dependencies from uv.lock.
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

COPY --from=ghcr.io/astral-sh/uv:0.12.19@sha256:04d046b13e60d6bcec73cbc5e1cad25d680dea90c8573340950a0ac2d1aef424 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app

# Dependency layer: only changes when the lockfile changes. --frozen fails if the
# lock is out of date instead of silently re-resolving.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data ./data

# Runs as root on purpose: a host bind mount that Docker creates is root-owned, and a
# non-root user could not write reports into it (see docs/DECISIONS.md).
RUN mkdir -p /app/reports

# No network is needed at runtime: run with `docker run --network none ...`.
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["run-all", "--seed", "42", "--accounts", "50", "--clients", "data/sample/clients.yaml", "--out", "reports"]
