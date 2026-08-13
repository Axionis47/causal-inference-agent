# Match the existing computation base. This profile uses only the installed standard library.
FROM python:3.12-slim@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704
WORKDIR /opt/experiment
COPY --chmod=0444 backend/analysis_run/cluster_runtime.py ./cluster_runtime.py
USER 65532:65532
ENTRYPOINT ["python", "-I", "-B", "/opt/experiment/cluster_runtime.py"]
CMD ["manifest"]
