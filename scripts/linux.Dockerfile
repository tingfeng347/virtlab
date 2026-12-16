# Test the same Qt/MuJoCo project on Linux, including software-only hosts.
FROM python:3.12-slim-trixie
WORKDIR /opt/virtlab
# Use EGL even for Mesa software rendering. Loading OSMesa before PyTorch's
# Triton extension can crash SGD on translated x86_64 hosts.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH" \
    QT_QPA_PLATFORM=offscreen MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
RUN apt-get -o Acquire::Retries=3 update && apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
    g++ cmake make libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libosmesa6 libglfw3 \
    libdbus-1-3 libgssapi-krb5-2 libglib2.0-0t64 libfontconfig1 libxkbcommon0 libxkbcommon-x11-0 \
    libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libxcb-xinerama0 \
    libxcb-randr0 libxcb-render-util0 libxcb-xfixes0 libxrender1 libxi6 fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir uv==0.13.9
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-cache
# Optional PyTorch build for NVIDIA Container Toolkit hosts, or CPU-only PyTorch.
ARG TORCH_BUILD=none
RUN case "$TORCH_BUILD" in \
    none) ;; \
    cu132|cpu) uv pip install --python /opt/venv/bin/python --only-binary :all: --no-cache \
        --index "https://download.pytorch.org/whl/$TORCH_BUILD" "torch==2.15.0+$TORCH_BUILD" \
        && uv pip check --python /opt/venv/bin/python ;; \
    *) echo "Expected TORCH_BUILD=none, cu132 or cpu" >&2; exit 1 ;; \
    esac
COPY CMakeLists.txt ./
COPY native native/
COPY scripts scripts/
COPY virtlab virtlab/
COPY tests tests/
COPY ["docs/原型图/GUI/", "docs/原型图/GUI/"]
RUN python scripts/build_native.py
CMD ["python", "-m", "virtlab", "hardware"]
