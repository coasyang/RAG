@echo off
REM 启动Flask API服务 (Windows)

echo ============================================================
echo 启动 RAG知识库问答机器人 Flask API 服务
echo ============================================================

REM 检查虚拟环境
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 虚拟环境不存在，请先创建虚拟环境
    echo 运行: python -m venv .venv
    pause
    exit /b 1
)

REM 激活虚拟环境并启动服务
echo [信息] 启动API服务...
echo [信息] 服务地址: http://localhost:5000
echo [信息] API文档: http://localhost:5000/api/health
echo [信息] 按 Ctrl+C 停止服务
echo.

.venv\Scripts\python.exe app.py

pause

