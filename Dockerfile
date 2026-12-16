# syntax=docker/dockerfile:1.7

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels .

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    ARGUS_CONFIG=/app/configs/default.yaml \
    ARGUS__STORAGE__SQLITE_PATH=/data/argus.sqlite3 \
    ARGUS__OBSERVABILITY__TRACE_DIR=/data/traces
RUN groupadd --system argus && useradd --system --gid argus --home /app argus \
    && mkdir -p /data && chown argus:argus /data
WORKDIR /app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
COPY configs ./configs
USER argus
EXPOSE 8080
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz').status==200 else 1)"
ENTRYPOINT ["argus"]
CMD ["serve"]
