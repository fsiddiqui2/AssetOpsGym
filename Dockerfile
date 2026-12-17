# syntax=docker/dockerfile:1
# One container: CouchDB (loopback) + the gym's OpenEnv server,
# which spawns AssetOpsBench's IoT and WO MCP servers per session.
#   docker build -t openenv-assetopsgym .
#   docker run --rm -p 8000:8000 openenv-assetopsgym
ARG COUCHDB_IMAGE=couchdb:3.5.3@sha256:4e8e0a366208a87d5059b0f4fcbefff13c32401a655d4629c19be6288ea77675
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.16

FROM ${UV_IMAGE} AS uv

FROM ${COUCHDB_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
# venvs and their Python live at the paths the runtime uses
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# AssetOpsBench at a pinned public commit. Only the IoT and WO
# servers run here, so only their dependency closure is
# installed, at the versions in AOB's uv.lock (a full sync
# pulls torch and CUDA, 8 GB).
ARG AOB_COMMIT=566b9296a02fee21817665933ea1e5332f1371cd
WORKDIR /opt/AssetOpsBench
RUN curl -fsSL https://codeload.github.com/IBM/AssetOpsBench/tar.gz/${AOB_COMMIT} \
    | tar xz --strip-components=1
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-emit-project --no-hashes \
        -o /tmp/aob-lock.txt \
 && uv venv --python 3.12.12 .venv \
 && uv pip install --python .venv/bin/python -c /tmp/aob-lock.txt \
        couchdb3 "mcp[cli]" pydantic python-dotenv httpx requests \
 && uv pip install --python .venv/bin/python --no-deps . \
 && .venv/bin/python -c "import servers.iot.main, servers.wo.main"

# The gym: locked deps, no extras (agents run outside).
WORKDIR /app/assetopsgym
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --python 3.13.0
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-editable --python 3.13.0

FROM ${COUCHDB_IMAGE}
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/AssetOpsBench/.venv /opt/AssetOpsBench/.venv
COPY --from=build /app/assetopsgym/.venv /app/assetopsgym/.venv
COPY infra/docker-entrypoint.sh /usr/local/bin/aog-entrypoint
ENV PATH=/app/assetopsgym/.venv/bin:$PATH \
    AOB_DIR=/opt/AssetOpsBench \
    COUCHDB_URL=http://127.0.0.1:5984 \
    PORT=8000 \
    MAX_CONCURRENT_ENVS=4
USER couchdb
WORKDIR /opt/couchdb
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1
ENTRYPOINT ["tini", "--", "aog-entrypoint"]
CMD ["server"]
