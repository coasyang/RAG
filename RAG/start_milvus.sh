#!/bin/bash
# Milvus Docker 启动脚本 (Linux/Mac)

echo "============================================================"
echo "启动 Milvus 向量数据库"
echo "============================================================"

# 检查Docker是否运行
if ! docker ps > /dev/null 2>&1; then
    echo "[错误] Docker 未运行，请先启动 Docker"
    exit 1
fi

# 检查Milvus容器是否已存在
if docker ps -a --format "{{.Names}}" | grep -q "^milvus-standalone$"; then
    echo "[信息] Milvus 容器已存在，检查运行状态..."
    if docker ps --format "{{.Names}}" | grep -q "^milvus-standalone$"; then
        echo "[信息] Milvus 已经在运行中"
        docker ps --filter "name=milvus-standalone"
    else
        echo "[信息] 启动已存在的 Milvus 容器..."
        docker start milvus-standalone
        sleep 5
    fi
else
    echo "[信息] 创建并启动新的 Milvus 容器..."
    docker run -d \
      --name milvus-standalone \
      -p 19530:19530 \
      -p 9091:9091 \
      -v milvus-data:/var/lib/milvus \
      milvusdb/milvus:latest \
      standalone
    
    if [ $? -ne 0 ]; then
        echo "[错误] Milvus 启动失败"
        exit 1
    fi
    
    echo "[信息] 等待 Milvus 启动（约30秒）..."
    sleep 30
fi

# 检查健康状态
echo "[信息] 检查 Milvus 健康状态..."
if curl -s http://localhost:9091/healthz > /dev/null 2>&1; then
    echo "[成功] Milvus 已成功启动并运行正常！"
    echo ""
    echo "Milvus 连接信息:"
    echo "  - 地址: localhost:19530"
    echo "  - 健康检查: http://localhost:9091/healthz"
    echo ""
    echo "现在可以运行 upload_pdf.py 上传PDF文件了"
else
    echo "[警告] Milvus 健康检查失败，但容器可能仍在启动中"
    echo "请稍等片刻后再次检查，或运行: curl http://localhost:9091/healthz"
fi

