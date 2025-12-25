# 启动 Milvus 向量数据库

## 方法1：使用 Docker 命令（最简单）

在 PowerShell 或 CMD 中运行：

```bash
docker run -d --name milvus-standalone -p 19530:19530 -p 9091:9091 -v milvus-data:/var/lib/milvus milvusdb/milvus:latest standalone
```

**注意**：首次运行需要下载镜像（约500MB-1GB），请耐心等待。

## 方法2：如果容器已存在

如果之前已经创建过容器，只需要启动它：

```bash
docker start milvus-standalone
```

## 检查 Milvus 是否启动成功

等待约30秒后，运行以下命令检查：

```bash
# 检查容器状态
docker ps | findstr milvus-standalone

# 检查健康状态
curl http://localhost:9091/healthz
```

如果返回 `OK`，说明 Milvus 运行正常。

## 查看日志（如果启动失败）

```bash
docker logs milvus-standalone
```

## 停止 Milvus

```bash
docker stop milvus-standalone
```

## 删除容器（如果需要重新开始）

```bash
docker stop milvus-standalone
docker rm milvus-standalone
```

