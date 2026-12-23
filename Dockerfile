# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM python:3.11-slim AS build
COPY --from=uv /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Install the dependencies first: they change far less often than the code.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

FROM python:3.11-slim
# Run as an ordinary user, in a directory it owns.
RUN useradd --create-home --uid 10001 stuntllm
COPY --from=build --chown=stuntllm:stuntllm /app /app
USER stuntllm
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
# In a container the server has to listen on every interface; the log keeps request bodies.
# Set as variables and not as flags, so that `docker run -e STUNTLLM_...` can change them.
ENV STUNTLLM_HOST=0.0.0.0 STUNTLLM_PORT=8000
CMD ["stuntllm"]
