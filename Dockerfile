# Base images are pinned by digest so a rebuild cannot silently pick up a
# different image. Bump the tag and digest together when updating.
FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS builder

WORKDIR /app/env

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy the uv binary from the pinned image instead of piping a remote
# installer script into the shell.
COPY --from=uv /uv /uvx /usr/local/bin/

COPY . /app/env

# --locked fails the build if uv.lock is out of date instead of re-resolving.
RUN uv sync --locked --no-install-project --no-editable

RUN uv sync --locked --no-editable

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

WORKDIR /app/env

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user (uid 1000 matches Hugging Face Spaces).
RUN useradd --create-home --uid 1000 app

COPY --from=builder /app/env/.venv /app/.venv
COPY --from=builder /app/env /app/env

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/env"
# Gradio UI at /web (redirects to /web/) for Hugging Face Spaces and manual debugging.
ENV ENABLE_WEB_INTERFACE=true

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["sh", "-c", "cd /app/env && uvicorn server.app:app --host 0.0.0.0 --port 8000 --ws-ping-interval 300 --ws-ping-timeout 300"]
