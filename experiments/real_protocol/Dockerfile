FROM python@sha256:423ed6ab25b1921a477529254bfeeabf5855151dc2c3141699a1bfc852199fbf

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY trixie-main.sources /etc/apt/sources.list.d/debian.sources

RUN apt-get -o Acquire::Retries=10 update \
    && apt-get -o Acquire::Retries=10 install -y --no-install-recommends iproute2 iputils-ping tcpdump procps \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --retries 10 --timeout 120 --no-cache-dir \
    aioquic==1.3.0 \
    pandas==3.0.3 \
    cryptography==49.0.0

RUN python -m pip install --retries 10 --timeout 120 --no-cache-dir gmssl==3.2.2

WORKDIR /workspace
