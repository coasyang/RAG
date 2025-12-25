# Milvus Docker 启动指南

## 快速启动（单机版）

### 方式1：使用 docker run（最简单）

```bash
docker run -d \
  --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  -v milvus-data:/var/lib/milvus \
  milvusdb/milvus:latest \
  standalone
```

### 方式2：使用 docker-compose（推荐）

创建 `docker-compose.yml` 文件：

```yaml
version: '3.5'

services:
  etcd:
    container_name: milvus-etcd
    image: quay.io/coreos/etcd:v3.5.5
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
      - ETCD_SNAPSHOT_COUNT=50000
    volumes:
      - etcd-data:/etcd
    command: etcd -advertise-client-urls=http://127.0.0.1:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3

  minio:
    container_name: milvus-minio
    image: minio/minio:RELEASE.2023-03-20T20-16-18Z
    environment:
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
    ports:
      - "9001:9001"
      - "9000:9000"
    volumes:
      - minio-data:/minio_data
    command: minio server /minio_data --console-address ":9001"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 30s
      timeout: 20s
      retries: 3

  standalone:
    container_name: milvus-standalone
    image: milvusdb/milvus:v2.3.0
    command: ["milvus", "run", "standalone"]
    security_opt:
      - seccomp:unconfined
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    volumes:
      - milvus-data:/var/lib/milvus
    ports:
      - "19530:19530"
      - "9091:9091"
    depends_on:
      - "etcd"
      - "minio"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      start_period: 90s
      timeout: 20s
      retries: 3

volumes:
  etcd-data:
  minio-data:
  milvus-data:
```

然后运行：

```bash
docker-compose up -d
```

## 验证 Milvus 是否启动成功

### 检查容器状态

```bash
docker ps | grep milvus
```

应该看到 milvus-standalone 容器在运行。

### 检查健康状态

```bash
curl http://localhost:9091/healthz
```

如果返回 `OK`，说明 Milvus 运行正常。

### 查看日志

```bash
# 查看所有日志
docker logs milvus-standalone

# 实时查看日志
docker logs -f milvus-standalone
```

## 停止和删除

### 停止容器

```bash
# 使用 docker run 启动的
docker stop milvus-standalone

# 使用 docker-compose 启动的
docker-compose down
```

### 删除容器和数据

```bash
# 删除容器（保留数据）
docker rm milvus-standalone

# 删除容器和数据卷
docker rm -v milvus-standalone

# 使用 docker-compose 删除所有（包括数据）
docker-compose down -v
```

## 常用端口说明

- **19530**: Milvus gRPC 端口（用于客户端连接）
- **9091**: Milvus HTTP 端口（用于健康检查和监控）
- **2379**: etcd 端口（如果使用完整版）
- **9000**: MinIO 端口（如果使用完整版）
- **9001**: MinIO Console 端口（如果使用完整版）

## 数据持久化

使用 `-v milvus-data:/var/lib/milvus` 可以将数据持久化到 Docker volume，即使容器删除，数据也不会丢失。

查看数据卷：

```bash
docker volume ls
docker volume inspect milvus-data
```

## 故障排除

### 端口被占用

如果端口被占用，可以修改端口映射：

```bash
docker run -d \
  --name milvus-standalone \
  -p 19531:19530 \  # 修改主机端口
  -p 9092:9091 \     # 修改主机端口
  milvusdb/milvus:latest \
  standalone
```

然后在配置文件中修改端口：

```json
{
  "milvus_port": 19531
}
```

### 容器启动失败

查看详细日志：

```bash
docker logs milvus-standalone
```

### 内存不足

Milvus 需要足够的内存，建议至少 4GB。如果内存不足，可以：

1. 增加 Docker 内存限制
2. 使用更轻量的配置

## 连接到 Milvus

在 Python 代码中连接：

```python
from pymilvus import connections

connections.connect(
    alias="default",
    host="localhost",
    port="19530"  # 如果修改了端口，这里也要改
)
```

## 更多信息

- Milvus 官方文档: https://milvus.io/docs
- Docker Hub: https://hub.docker.com/r/milvusdb/milvus

