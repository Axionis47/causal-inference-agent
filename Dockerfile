FROM python:3.12-slim@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704
WORKDIR /app
RUN pip install --no-cache-dir uv==0.12.0
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache
COPY backend ./backend
COPY docker/explore.requirements.txt docker/experiment_program.py docker/synthetic_experiment_dispatcher.py ./docker/
COPY migrations ./migrations
COPY alembic.ini ./
RUN useradd --uid 10001 --create-home app && mkdir /storage && chown app:app /storage
USER app
ENV STORAGE_DIR=/storage
EXPOSE 8008
CMD [".venv/bin/uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8008"]
