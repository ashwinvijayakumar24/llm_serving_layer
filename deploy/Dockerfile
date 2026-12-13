# One image for both fleet roles on kind:
#   mock replica   python -m serving.fleet.mock_replica --host 0.0.0.0 --port 8000
#   fleet router   uvicorn serving.fleet.app:build_fleet_router --factory ...
# CPU only: no torch, no model. The router role shells out to kubectl
# (serving/fleet/k8s_orch.py), so a static kubectl binary is included,
# checked against its published sha256.
#
#   docker build -f deploy/Dockerfile -t llm-fleet:dev .
FROM python:3.11-slim

ARG KUBECTL_VERSION=v1.34.1
ARG TARGETARCH
# Plain `python -c` rather than a heredoc so the legacy builder works too.
RUN python -c "import hashlib, os, urllib.request as u; \
arch = os.environ.get('TARGETARCH') or {'x86_64': 'amd64', 'aarch64': 'arm64'}[os.uname().machine]; \
url = 'https://dl.k8s.io/release/' + os.environ['KUBECTL_VERSION'] + '/bin/linux/' + arch + '/kubectl'; \
data = u.urlopen(url, timeout=120).read(); \
want = u.urlopen(url + '.sha256', timeout=60).read().decode().split()[0]; \
assert hashlib.sha256(data).hexdigest() == want, 'kubectl sha256 mismatch'; \
open('/usr/local/bin/kubectl', 'wb').write(data); \
os.chmod('/usr/local/bin/kubectl', 0o755)" \
 && kubectl version --client

RUN pip install --no-cache-dir "fastapi>=0.111" "uvicorn>=0.29" "httpx>=0.27" "pydantic>=2.7"

WORKDIR /app
COPY serving/ /app/serving/
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
RUN useradd --uid 10001 --no-create-home fleet
USER 10001
EXPOSE 8000 9000
CMD ["python", "-m", "serving.fleet.mock_replica", "--host", "0.0.0.0", "--port", "8000"]
