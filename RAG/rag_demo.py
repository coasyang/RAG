"""
RAG系统完整演示

展示RAG系统的所有主要功能
"""

import os
from langchain_rag import (
    DocumentService, 
    QueryService, 
    SystemConfig,
    ConfigService,
    QueryConfig
)


def demo_document_management():
    """演示文档管理功能"""
    print("\n" + "="*60)
    print("📄 文档管理演示")
    print("="*60)
    
    # 初始化服务
    doc_service = DocumentService()
    
    # 1. 上传单个文档
    print("\n1. 上传单个文档")
    test_file = "test_documents/sample.txt"
    if os.path.exists(test_file):
        try:
            doc_id = doc_service.upload_document(test_file)
            print(f"   ✓ 文档上传成功: {doc_id[:8]}...")
        except Exception as e:
            print(f"   ✗ 上传失败: {str(e)}")
    else:
        print(f"   ⚠ 文件不存在: {test_file}")
    
    # 2. 批量上传
    print("\n2. 批量上传文档")
    files = [
        "test_documents/sample.txt",
        "test_documents/sample.md"
    ]
    existing_files = [f for f in files if os.path.exists(f)]
    if existing_files:
        doc_ids = doc_service.batch_upload_documents(existing_files)
        print(f"   ✓ 成功上传 {len(doc_ids)} 个文档")
    else:
        print("   ⚠ 没有可用的测试文件")
    
    # 3. 列出所有文档
    print("\n3. 文档列表")
    documents = doc_service.list_documents()
    if documents:
        for doc in documents:
            print(f"   - {os.path.basename(doc['source'])}")
            print(f"     ID: {doc['id'][:8]}..., 块数: {doc['chunk_count']}")
    else:
        print("   (无文档)")
    
    # 4. 向量存储统计
    print("\n4. 向量存储统计")
    stats = doc_service.get_vector_store_stats()
    print(f"   总文档数: {stats['total_documents']}")
    print(f"   总向量数: {stats['total_vectors']}")
    print(f"   索引类型: {stats['index_type']}")


def demo_query_processing():
    """演示查询处理功能"""
    print("\n" + "="*60)
    print("🔍 查询处理演示")
    print("="*60)
    
    # 初始化服务
    doc_service = DocumentService()
    query_service = QueryService(doc_service)
    
    # 确保有文档
    if doc_service.list_documents():
        print("\n✓ 检测到已上传的文档")
    else:
        print("\n⚠ 警告: 没有文档，查询可能无法返回有用结果")
        print("   请先上传一些文档")
    
    # 1. 基本查询
    print("\n1. 基本查询")
    query = "文档的主要内容是什么？"
    print(f"   问题: {query}")
    try:
        response = query_service.answer_query(query)
        print(f"   回答: {response.answer[:200]}...")
        print(f"   置信度: {response.confidence_score:.3f}")
        print(f"   处理时间: {response.processing_time:.3f}秒")
    except Exception as e:
        print(f"   ✗ 查询失败: {str(e)}")
    
    # 2. 自定义配置查询
    print("\n2. 自定义配置查询")
    custom_config = QueryConfig(
        max_documents=5,
        rerank_top_k=3,
        max_tokens=256,
        temperature=0.5,
        include_sources=True
    )
    query = "请总结文档的要点"
    print(f"   问题: {query}")
    try:
        response = query_service.answer_query(query, config=custom_config)
        print(f"   回答: {response.answer[:200]}...")
        print(f"   来源文档数: {len(response.sources)}")
    except Exception as e:
        print(f"   ✗ 查询失败: {str(e)}")
    
    # 3. 文档搜索（不生成回答）
    print("\n3. 文档搜索（仅检索）")
    query = "关键词搜索"
    print(f"   搜索: {query}")
    try:
        documents = query_service.search_documents(query, k=3, rerank=True)
        print(f"   找到 {len(documents)} 个相关文档:")
        for i, doc in enumerate(documents, 1):
            print(f"   {i}. {doc.content[:100]}...")
    except Exception as e:
        print(f"   ✗ 搜索失败: {str(e)}")
    
    # 4. 查询历史
    print("\n4. 查询历史")
    history = query_service.get_query_history(limit=5)
    print(f"   最近 {len(history)} 条查询:")
    for i, resp in enumerate(history, 1):
        print(f"   {i}. {resp.query[:50]}...")
        print(f"      置信度: {resp.confidence_score:.3f}, 时间: {resp.processing_time:.3f}秒")


def demo_configuration():
    """演示配置管理功能"""
    print("\n" + "="*60)
    print("⚙️ 配置管理演示")
    print("="*60)
    
    config_service = ConfigService()
    
    # 1. 加载配置
    print("\n1. 加载配置")
    try:
        config = config_service.load_config("config/default_config.json")
        print("   ✓ 配置加载成功")
        print(f"   嵌入模型: {config.embedding_model_name}")
        print(f"   语言模型: {config.llm_model_name}")
        print(f"   块大小: {config.chunk_size}")
    except Exception as e:
        print(f"   ✗ 配置加载失败: {str(e)}")
        config = config_service.get_config()
        print("   使用默认配置")
    
    # 2. 更新配置
    print("\n2. 更新配置")
    try:
        config_service.update_config({
            "chunk_size": 1200,
            "chunk_overlap": 300
        })
        print("   ✓ 配置更新成功")
        new_chunk_size = config_service.get_value("chunk_size")
        print(f"   新块大小: {new_chunk_size}")
    except Exception as e:
        print(f"   ✗ 配置更新失败: {str(e)}")
    
    # 3. 系统统计
    print("\n3. 系统统计")
    doc_service = DocumentService()
    query_service = QueryService(doc_service)
    stats = query_service.get_system_stats()
    print(f"   总查询数: {stats['total_queries']}")
    print(f"   向量存储文档数: {stats['vector_store']['total_documents']}")


def main():
    """主函数"""
    print("\n" + "="*60)
    print("🚀 RAG系统完整演示")
    print("="*60)
    print("\n本演示将展示RAG系统的主要功能:")
    print("  1. 文档管理（上传、列表、统计）")
    print("  2. 查询处理（问答、搜索、历史）")
    print("  3. 配置管理（加载、更新、统计）")
    
    # 运行演示
    try:
        demo_document_management()
        demo_query_processing()
        demo_configuration()
        
        print("\n" + "="*60)
        print("✅ 演示完成！")
        print("="*60)
        print("\n提示:")
        print("  - 确保Ollama服务正在运行")
        print("  - 确保已安装所需模型（bge-m3, qwen2.5:0.5b-instruct, bge-reranker）")
        print("  - 在test_documents目录下放置一些测试文档")
        
    except KeyboardInterrupt:
        print("\n\n⚠ 演示被用户中断")
    except Exception as e:
        print(f"\n\n✗ 演示过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


