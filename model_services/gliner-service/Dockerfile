FROM python:3.10-slim

WORKDIR /app

# 配置国内 Debian 源（阿里云）和 Hugging Face 镜像
RUN sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources \
    && sed -i 's/security.debian.org/mirrors.aliyun.com\/debian-security/g' /etc/apt/sources.list.d/debian.sources

# 安装系统依赖
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# 配置pip全局使用阿里云源
RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

COPY requirements.txt .

# 安装Python依赖
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# 为torch相关包使用阿里云CPU专用源
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -f https://mirrors.aliyun.com/pytorch-wheels/cpu \
                torch torchvision torchaudio

COPY app ./app

# 设置 HuggingFace 国内镜像和模型缓存路径
ENV HF_ENDPOINT=https://hf-mirror.com
ENV HF_HOME=/root/.cache/huggingface
ENV TRANSFORMERS_CACHE=/root/.cache/huggingface

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8005"]

