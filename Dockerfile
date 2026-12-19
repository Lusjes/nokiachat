# NokiaChat — 任意 Docker 主机 / NAS 用镜像
# 构建：在项目根目录执行  docker build -t nokiachat .
# 运行：见 docker-compose.yml
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY app/server.py /app/server.py

ENV HOST=0.0.0.0 \
    PORT=8080 \
    FFMPEG=/usr/bin/ffmpeg \
    LLM_KEY_FILE=/data/llm.key \
    LOG_PATH=/data/visit.log \
    UPLOAD_DIR=/data/uploads

VOLUME ["/data"]
EXPOSE 8080

CMD ["python3", "/app/server.py"]
