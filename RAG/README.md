# LangChain RAG System

基于LangChain框架的检索增强生成（RAG）系统，使用Milvus向量数据库、BGE系列模型（HTTP接口）和Qwen3-32B语言模型。

## 🚀 核心特性

- **LangChain核心流程**: 使用LangChain构建完整的RAG流程
- **Milvus向量数据库**: 高性能、可扩展的向量存储
- **Qwen3-32B大模型**: 强大的语言生成能力
- **BGE系列模型**: HTTP接口调用，灵活部署
- **HanLP语义分割**: 智能文本分割，块大小限制在50-4000字符
- **HTTP协议集成**: 所有模型通过HTTP接口调用

## 📋 技术栈

- **框架**: LangChain
- **向量数据库**: Milvus
- **文本分割**: HanLP语义分割
- **嵌入模型**: BGE-M3 (HTTP接口)
- **语言模型**: Qwen3-32B (HTTP接口)
- **重排序模型**: BGE-reranker (HTTP接口)

## 🔧 配置说明

### 1. 修改HTTP接口地址

所有模型都通过HTTP接口调用，请在以下文件中修改为你自己的接口地址：

#### 嵌入模型 (BGE-M3)
文件: `langchain_rag/components/embedding_model_http.py`
- 第47行: `self.api_url` - 修改为你的BGE嵌入模型HTTP接口地址
- 第51行: `self.embed_endpoint` - 修改为你的接口路径

#### 语言模型 (Qwen3-32B)
文件: `langchain_rag/components/language_model_http.py`
- 第47行: `self.api_url` - 修改为你的Qwen3-32B HTTP接口地址
- 第52行: `self.chat_endpoint` - 修改为你的接口路径

#### 重排序模型 (BGE-reranker)
文件: `langchain_rag/components/reranker_http.py`
- 第47行: `self.api_url` - 修改为你的BGE重排序模型HTTP接口地址
- 第52行: `self.rerank_endpoint` - 修改为你的接口路径

### 2. 配置文件

编辑 `config/default_config.json`:

```json
{
  "embedding_api_url": "http://your-bge-embedding-server:port",
  "llm_api_url": "http://your-qwen3-32b-server:port",
  "reranker_api_url": "http://your-bge-reranker-server:port",
  "milvus_host": "localhost",
  "milvus_port": 19530
}
```

## 📦 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- `langchain>=0.1.0`
- `langchain-community>=0.0.20`
- `pymilvus>=2.3.0`
- `hanlp>=2.1.0`
- `requests>=2.28.0`

## 🏃 快速开始

### 1. 启动Milvus

确保Milvus服务正在运行：

#### 方式1：快速启动（单机版，推荐）

```bash
docker run -d \
  --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  -v milvus-data:/var/lib/milvus \
  milvusdb/milvus:latest \
  standalone
```

#### 方式2：使用 docker-compose（完整版，包含 etcd 和 MinIO）

创建 `docker-compose.yml` 文件（参考 `docker-milvus-start.md`），然后运行：

```bash
docker-compose up -d
```

#### 验证 Milvus 是否启动成功

```bash
# 检查容器状态
docker ps | grep milvus

# 检查健康状态
curl http://localhost:9091/healthz
```

如果返回 `OK`，说明 Milvus 运行正常。

详细说明请参考 `docker-milvus-start.md` 文件。

### 2. 配置模型接口

按照上面的说明修改HTTP接口地址。

### 3. 运行示例

```bash
# 快速开始
python quick_start.py

# 完整演示
python rag_demo.py
```

## 🌐 Flask API 服务

### 启动API服务

```bash
# Windows
start_api.bat

# Linux/Mac
chmod +x start_api.sh
./start_api.sh

# 或直接运行
python app.py
```

服务将在 `http://localhost:5000` 启动

### 测试API

```bash
python test_api.py
```

### API文档

详细API文档请参考 [API使用文档.md](API使用文档.md)

### 快速测试

```bash
# 健康检查
curl http://localhost:5000/api/health

# 上传文档
curl -X POST http://localhost:5000/api/documents/upload \
  -F "file=@document.pdf"

# 查询
curl -X POST http://localhost:5000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "文档的主要内容是什么？"}'
```

## 💡 使用示例

### 上传PDF文件

```python
from langchain_rag import DocumentService, QueryService

# 初始化服务
doc_service = DocumentService()
query_service = QueryService(doc_service)

# 方式1: 上传单个PDF文件
doc_id = doc_service.upload_document("path/to/your/document.pdf")

# 方式2: 批量上传多个PDF文件
pdf_files = [
    "path/to/file1.pdf",
    "path/to/file2.pdf",
    "path/to/file3.pdf"
]
doc_ids = doc_service.batch_upload_documents(pdf_files)

# 查询
response = query_service.answer_query("你的问题")
print(response.answer)
```

### 支持的文件格式

- **PDF文件** (.pdf)
- **Word文档** (.docx, .doc)
- **文本文件** (.txt)
- **Markdown文件** (.md, .markdown)

### 快速开始

运行示例文件：

```bash
# 上传PDF文件示例
python upload_pdf.py

# 快速开始示例
python quick_start.py

# 完整演示
python rag_demo.py
```

## 📝 API接口格式说明

### 嵌入模型接口

**请求格式**:
```json
{
  "model": "bge-m3",
  "input": "文本内容"
}
```

**响应格式** (支持多种格式):
```json
{
  "data": [{"embedding": [0.1, 0.2, ...]}]
}
```

### 语言模型接口

**请求格式** (OpenAI兼容):
```json
{
  "model": "Qwen3-32B",
  "messages": [
    {"role": "user", "content": "问题"}
  ],
  "max_tokens": 2048,
  "temperature": 0.7
}
```

**响应格式**:
```json
{
  "choices": [{
    "message": {
      "content": "回答内容"
    }
  }]
}
```

### 重排序模型接口

**请求格式**:
```json
{
  "model": "bge-reranker",
  "query": "查询文本",
  "documents": ["文档1", "文档2", ...],
  "top_n": 10
}
```

**响应格式**:
```json
{
  "results": [
    {"index": 0, "relevance_score": 0.95},
    {"index": 1, "relevance_score": 0.87}
  ]
}
```

## ⚙️ 系统架构

```
用户查询
    ↓
QueryService (查询服务)
    ↓
1. 生成查询向量 (BGEEmbeddingModelHTTP)
    ↓
2. Milvus向量检索
    ↓
3. BGE重排序 (BGERerankerHTTP)
    ↓
4. 生成回答 (QwenLanguageModelHTTP)
    ↓
返回答案
```

## 🔍 主要组件

- **LangChainDocumentLoader**: LangChain文档加载器
- **HanLPTextSplitter**: HanLP语义文本分割器（50-4000字符限制）
- **BGEEmbeddingModelHTTP**: BGE嵌入模型HTTP接口
- **MilvusVectorStore**: Milvus向量存储
- **BGERerankerHTTP**: BGE重排序HTTP接口
- **QwenLanguageModelHTTP**: Qwen3-32B语言模型HTTP接口

## 📌 注意事项

1. **HTTP接口地址**: 所有TODO标记的地方都需要修改为你自己的接口地址
2. **API格式**: 根据你的实际API格式修改请求和响应解析逻辑
3. **Milvus服务**: 确保Milvus服务正常运行
4. **模型服务**: 确保所有模型HTTP服务正常运行
5. **HanLP模型**: 首次运行会自动下载HanLP模型（可能需要一些时间）

## 🐛 故障排除

### Milvus连接失败
- 检查Milvus服务是否启动
- 检查端口是否正确（默认19530）
- 检查网络连接

### HTTP接口调用失败
- 检查接口地址是否正确
- 检查API格式是否匹配
- 查看日志了解详细错误信息

### HanLP加载失败
- 系统会自动使用回退方法
- 确保网络连接正常以下载模型
- 检查hanlp包是否正确安装

## 📄 许可证

MIT License
