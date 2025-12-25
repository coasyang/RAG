#!/bin/bash
# 启动Flask API服务 (Linux/Mac)

echo "============================================================"
echo "启动 RAG知识库问答机器人 Flask API 服务"
echo "============================================================"

# 检查虚拟环境
if [ ! -f ".venv/bin/python" ]; then
    echo "[错误] 虚拟环境不存在，请先创建虚拟环境"
    echo "运行: python3 -m venv .venv"
    exit 1
fi

# 激活虚拟环境并启动服务
echo "[信息] 启动API服务..."
echo "[信息] 服务地址: http://localhost:5000"
echo "[信息] API文档: http://localhost:5000/api/health"
echo "[信息] 按 Ctrl+C 停止服务"
echo ""

source .venv/bin/activate
python app.py

