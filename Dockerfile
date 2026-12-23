FROM node:20-bookworm-slim AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
ARG VITE_API_BASE=/api
ENV VITE_API_BASE=${VITE_API_BASE}
RUN npm run build \
    && rm -rf dist/ns-3.46.1

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FRONTEND_DIST=/app/frontend/dist

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential cmake \
       libgomp1 \
       autotools-dev autoconf libtool apache2-dev iptables \
       protobuf-compiler libprotobuf-dev pkg-config \
       dnsmasq-base iproute2 iperf3 git ca-certificates \
    && git clone --depth 1 https://github.com/ravinet/mahimahi.git /tmp/mahimahi \
    && cd /tmp/mahimahi \
    && ./autogen.sh && ./configure && make -j"$(nproc)" && make install \
    && cd / && rm -rf /tmp/mahimahi \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY algos ./algos
COPY configs ./configs
COPY data ./data
COPY envs ./envs
COPY fidelity ./fidelity
COPY linksim ./linksim
COPY models ./models
COPY ns-3.46.1 ./ns-3.46.1
COPY planning ./planning
COPY server ./server
COPY services ./services
COPY demo_server.py eval.py test.py train.py ./
COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist

EXPOSE 8000

CMD ["uvicorn", "server.api:app", "--host", "0.0.0.0", "--port", "8000"]
