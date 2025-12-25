"""
Flask API服务 - RAG知识库问答机器人

专注于问答功能，支持用户输入问题，返回基于知识库的答案
"""

from datetime import datetime
from typing import Dict, Any, Optional

from flask import Flask, request, jsonify
from flask_cors import CORS

from langchain_rag import DocumentService, QueryService, QueryConfig

# 初始化Flask应用
app = Flask(__name__, static_folder='static')
app.config['JSON_AS_ASCII'] = False  # 支持中文JSON

# 启用CORS（跨域请求）
CORS(app)

# 初始化服务（单例模式）
_document_service: Optional[DocumentService] = None
_query_service: Optional[QueryService] = None


def get_document_service() -> DocumentService:
    """获取文档服务实例（单例）"""
    global _document_service
    if _document_service is None:
        _document_service = DocumentService()
    return _document_service


def get_query_service() -> QueryService:
    """获取查询服务实例（单例）"""
    global _query_service
    if _query_service is None:
        _query_service = QueryService(get_document_service())
    return _query_service


def create_response(success: bool, data: Any = None, message: str = "", 
                   code: int = 200) -> tuple:
    """
    创建标准API响应
    
    Args:
        success: 是否成功
        data: 响应数据
        message: 响应消息
        code: HTTP状态码
        
    Returns:
        (响应数据, HTTP状态码)
    """
    response = {
        "success": success,
        "message": message,
        "data": data,
        "timestamp": datetime.now().isoformat()
    }
    return jsonify(response), code


# ==================== 根路径 ====================

@app.route('/', methods=['GET'])
def index():
    """根路径，显示API使用说明"""
    # 返回静态HTML页面
    try:
        return app.send_static_file('index.html')
    except Exception:
        # 如果静态文件不存在，返回JSON格式
        return jsonify({
            "service": "RAG知识库问答机器人",
            "version": "1.0.0",
            "endpoints": {
                "POST /api/query": "问答接口 - 用户输入问题，返回答案和来源文档片段"
            },
            "usage": {
                "method": "POST",
                "url": "http://localhost:5000/api/query",
                "headers": {
                    "Content-Type": "application/json"
                },
                "body": {
                    "query": "用户问题（必需）",
                    "top_k": "检索文档数量（可选，默认3）",
                    "top_n": "重排后保留数量（可选，默认1）",
                    "max_tokens": "最大生成token数（可选，默认2048）",
                    "temperature": "温度参数（可选，默认0.7）"
                },
                "example": {
                    "query": "文档的主要内容是什么？"
                }
            },
            "response": {
                "success": True,
                "data": {
                    "query": "用户问题",
                    "answer": "生成的答案",
                    "source": {
                        "content": "来源文档片段（top-1）",
                        "source": "文档路径",
                        "metadata": {}
                    },
                    "confidence_score": 0.95,
                    "processing_time": 2.345
                }
            }
        }), 200


# ==================== 问答接口 ====================

@app.route('/api/query', methods=['POST'])
def query():
    """
    问答接口 - 核心功能
    
    流程：
    1. 向量化查询文本
    2. Milvus检索，返回top-k=3
    3. 重排模型重排，返回top-n=1
    4. 构建prompt给LLM生成答案
    5. 返回答案和来源文档片段
    
    请求体 (JSON):
        {
            "query": "用户问题"（必需）,
            "top_k": 检索文档数量（可选，默认3）,
            "top_n": 重排后保留数量（可选，默认1）,
            "max_tokens": 最大生成token数（可选，默认2048）,
            "temperature": 温度参数（可选，默认0.7）
        }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return create_response(
                success=False,
                message="缺少必需参数: query",
                code=400
            )
        
        query_text = data['query'].strip()
        if not query_text:
            return create_response(
                success=False,
                message="查询内容不能为空",
                code=400
            )
        
        # 获取参数，默认值符合需求：top_k=3, top_n=1
        top_k = data.get('top_k', 3)  # Milvus检索返回3个
        top_n = data.get('top_n', 1)   # 重排后保留1个
        max_tokens = data.get('max_tokens', 2048)
        temperature = data.get('temperature', 0.7)
        
        # 构建查询配置
        query_config = QueryConfig(
            max_documents=top_k,      # Milvus检索top-k=3
            rerank_top_k=top_n,       # 重排后top-n=1
            max_tokens=max_tokens,
            temperature=temperature,
            include_sources=True       # 必须包含来源
        )
        
        # 执行查询
        query_service = get_query_service()
        response = query_service.answer_query(query_text, config=query_config)
        
        # 构建返回数据
        # 来源文档：显示重排后的top-1文档片段
        sources = []
        if response.sources:
            for doc in response.sources:
                sources.append({
                    "content": doc.content,
                    "source": doc.source,
                    "metadata": doc.metadata if hasattr(doc, 'metadata') and doc.metadata else {}
                })
        
        return create_response(
            success=True,
            data={
                "query": query_text,
                "answer": response.answer,
                "source": sources[0] if sources else None,  # top-1的来源文档
                "confidence_score": response.confidence_score,
                "processing_time": round(response.processing_time, 3)
            },
            message="查询成功"
        )
    except Exception as e:
        return create_response(
            success=False,
            message=f"查询失败: {str(e)}",
            code=500
        )


# ==================== 错误处理 ====================

@app.errorhandler(404)
def not_found(error):
    return create_response(
        success=False,
        message="接口不存在",
        code=404
    )


@app.errorhandler(500)
def internal_error(error):
    return create_response(
        success=False,
        message="服务器内部错误",
        code=500
    )


# ==================== 启动应用 ====================

if __name__ == '__main__':
    print("=" * 60)
    print("🤖 RAG知识库问答机器人 Flask API 服务")
    print("=" * 60)
    print("📝 功能说明:")
    print("   - POST /api/query - 问答接口（唯一接口）")
    print("=" * 60)
    print("🌐 服务地址: http://localhost:5000")
    print("=" * 60)
    
    # 开发环境运行
    app.run(
        host='0.0.0.0',  # 允许外部访问
        port=5000,
        debug=True  # 生产环境应设置为False
    )
