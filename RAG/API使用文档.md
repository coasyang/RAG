# RAG知识库问答机器人 API 使用文档

## 📋 概述

这是一个基于RAG（检索增强生成）的知识库问答机器人API服务。用户输入问题，系统会从已上传的知识库中检索相关信息并生成答案。

## 🚀 快速开始

### 1. 启动服务

```bash
python app.py
```

服务将在 `http://localhost:5000` 启动

### 2. 测试服务

```bash
curl -X POST http://localhost:5000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "你的问题"}'
```

## 📡 API接口

### 问答接口（唯一接口）

**接口**: `POST /api/query`

**功能**: 用户输入问题，返回基于知识库的答案

**流程**:
1. 向量化查询文本
2. Milvus检索，返回top-k=3
3. 重排模型重排，返回top-n=1
4. 构建prompt给LLM生成答案
5. 返回答案和来源文档片段

**请求格式**: `application/json`

**请求体**:
```json
{
  "query": "用户问题",
  "top_k": 3,
  "top_n": 1,
  "max_tokens": 2048,
  "temperature": 0.7
}
```

**参数说明**:
- `query` (必需): 用户问题
- `top_k` (可选): Milvus检索文档数量，默认3
- `top_n` (可选): 重排后保留文档数量，默认1
- `max_tokens` (可选): 最大生成token数，默认2048
- `temperature` (可选): 温度参数，默认0.7

**响应示例**:
```json
{
  "success": true,
  "message": "查询成功",
  "data": {
    "query": "文档的主要内容是什么？",
    "answer": "根据文档内容，主要介绍了...",
    "source": {
      "content": "相关文档片段内容...",
      "source": "/path/to/document.pdf",
      "metadata": {}
    },
    "confidence_score": 0.95,
    "processing_time": 2.345
  },
  "timestamp": "2025-12-25T12:00:00"
}
```

**cURL示例**:
```bash
curl -X POST http://localhost:5000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "文档的主要内容是什么？",
    "top_k": 3,
    "top_n": 1
  }'
```

**Python示例**:
```python
import requests

url = "http://localhost:5000/api/query"
data = {
    "query": "文档的主要内容是什么？",
    "top_k": 3,
    "top_n": 1
}

response = requests.post(url, json=data)
result = response.json()

if result['success']:
    print(f"问题: {result['data']['query']}")
    print(f"答案: {result['data']['answer']}")
    print(f"来源: {result['data']['source']['source']}")
    print(f"置信度: {result['data']['confidence_score']:.3f}")
else:
    print(f"错误: {result['message']}")
```

---

## 💡 完整使用示例

### 前端集成示例（JavaScript）

```javascript
// 问答功能
async function askQuestion(question) {
    const response = await fetch('http://localhost:5000/api/query', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            query: question,
            top_k: 3,
            top_n: 1
        })
    });
    
    const result = await response.json();
    
    if (result.success) {
        console.log('问题:', result.data.query);
        console.log('答案:', result.data.answer);
        console.log('来源:', result.data.source.source);
        console.log('置信度:', result.data.confidence_score);
        return result.data;
    } else {
        console.error('错误:', result.message);
        return null;
    }
}

// 使用示例
askQuestion('文档的主要内容是什么？');
```

### Python客户端示例

```python
import requests

class RAGClient:
    def __init__(self, base_url="http://localhost:5000/api"):
        self.base_url = base_url
    
    def ask(self, question, top_k=3, top_n=1):
        """提问"""
        url = f"{self.base_url}/query"
        data = {
            "query": question,
            "top_k": top_k,
            "top_n": top_n
        }
        
        response = requests.post(url, json=data)
        result = response.json()
        
        if result['success']:
            return {
                'answer': result['data']['answer'],
                'source': result['data']['source'],  # top-1的来源文档片段
                'confidence': result['data']['confidence_score']
            }
        else:
            raise Exception(result['message'])

# 使用示例
client = RAGClient()

# 提问
result = client.ask("文档的主要内容是什么？")
print(f"答案: {result['answer']}")
print(f"来源: {result['source']['source']}")
print(f"来源内容: {result['source']['content']}")
```

---

## ⚠️ 错误处理

### 标准错误响应格式

```json
{
  "success": false,
  "message": "错误描述",
  "data": null,
  "timestamp": "2025-12-25T12:00:00"
}
```

### 常见错误

- `400`: 请求参数错误（如缺少query参数）
- `404`: 接口不存在
- `500`: 服务器内部错误

### 错误处理示例

```python
import requests

try:
    response = requests.post(
        "http://localhost:5000/api/query",
        json={"query": ""}  # 空查询
    )
    result = response.json()
    
    if not result['success']:
        print(f"错误: {result['message']}")
        
except requests.exceptions.RequestException as e:
    print(f"网络错误: {e}")
except Exception as e:
    print(f"其他错误: {e}")
```

---

## 🔒 生产环境部署建议

1. **安全设置**:
   - 设置 `debug=False`
   - 使用 HTTPS
   - 添加 API Key 认证
   - 配置 CORS 白名单

2. **性能优化**:
   - 使用 Gunicorn 或 uWSGI 部署
   - 配置反向代理（Nginx）
   - 启用连接池

3. **监控**:
   - 添加日志记录
   - 监控响应时间
   - 设置错误告警

---

## 📝 注意事项

1. **知识库准备**: 确保已通过其他方式上传PDF文件到知识库
2. **服务依赖**: 确保以下服务正在运行：
   - Milvus 向量数据库
   - Ollama 服务（用于Embedding和Reranker）
   - LLM API服务（用于生成答案）
3. **响应时间**: 首次查询可能需要较长时间（模型加载等）

---

## 🆘 故障排查

### 问题1: 无法连接服务
- 检查服务是否启动: `curl http://localhost:5000/api/query`
- 检查端口是否被占用

### 问题2: 查询返回错误
- 检查是否有文档已上传到知识库
- 检查 Milvus 服务是否运行
- 检查 Ollama 服务是否运行
- 查看服务日志

### 问题3: 答案质量不佳
- 检查知识库中是否有相关内容
- 调整 `top_k` 和 `top_n` 参数
- 检查重排模型是否正常工作

---

## 📞 技术支持

如有问题，请查看服务日志或联系技术支持团队。
