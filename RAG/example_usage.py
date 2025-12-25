"""
RAG系统使用示例

这个文件展示了如何使用RAG系统进行文档上传和查询。
"""

from langchain_rag import DocumentService, QueryService, SystemConfig, ConfigService


def main():
    """主函数：演示RAG系统的基本使用"""
    
    print("=" * 60)
    print("RAG系统使用示例")
    print("=" * 60)
    
    # 方式1: 使用默认配置
    print("\n1. 初始化服务（使用默认配置）...")
    doc_service = DocumentService()
    query_service = QueryService(doc_service)
    
    # 方式2: 使用配置文件
    # config_service = ConfigService()
    # config = config_service.load_config("config/default_config.json")
    # doc_service = DocumentService(config)
    # query_service = QueryService(doc_service, config)
    
    # 方式3: 自定义配置
    # config = SystemConfig(
    #     embedding_api_url="http://localhost:11434",
    #     llm_api_url="http://localhost:11434",
    #     reranker_api_url="http://localhost:11434",
    #     chunk_size=1000,
    #     chunk_overlap=200
    # )
    # doc_service = DocumentService(config)
    # query_service = QueryService(doc_service, config)
    
    # 示例1: 上传文档
    print("\n2. 上传文档...")
    # 替换为你的文档路径
    test_files = [
        "test_documents/sample.txt",
        "test_documents/sample.md"
    ]
    
    doc_ids = []
    for file_path in test_files:
        try:
            import os
            if os.path.exists(file_path):
                print(f"  上传文档: {file_path}")
                doc_id = doc_service.upload_document(file_path)
                doc_ids.append(doc_id)
                print(f"  文档ID: {doc_id}")
            else:
                print(f"  文件不存在: {file_path}")
        except Exception as e:
            print(f"  上传失败: {str(e)}")
    
    if not doc_ids:
        print("  警告: 没有成功上传任何文档")
        print("  请确保test_documents目录下有示例文档")
        return
    
    # 查看文档列表
    print("\n3. 查看已上传的文档...")
    documents = doc_service.list_documents()
    for doc in documents:
        print(f"  - {doc['source']} (ID: {doc['id'][:8]}..., 块数: {doc['chunk_count']})")
    
    # 查看向量存储统计
    print("\n4. 向量存储统计...")
    stats = doc_service.get_vector_store_stats()
    print(f"  总文档数: {stats['total_documents']}")
    print(f"  总向量数: {stats['total_vectors']}")
    print(f"  索引类型: {stats['index_type']}")
    
    # 示例2: 查询
    print("\n5. 执行查询...")
    queries = [
        "文档的主要内容是什么？",
        "请总结一下文档的要点",
    ]
    
    for query in queries:
        print(f"\n  问题: {query}")
        try:
            response = query_service.answer_query(query)
            print(f"  回答: {response.answer}")
            print(f"  置信度: {response.confidence_score:.3f}")
            print(f"  处理时间: {response.processing_time:.3f}秒")
            if response.sources:
                print(f"  来源文档数: {len(response.sources)}")
        except Exception as e:
            print(f"  查询失败: {str(e)}")
    
    # 查看查询历史
    print("\n6. 查询历史...")
    history = query_service.get_query_history(limit=5)
    print(f"  最近 {len(history)} 条查询:")
    for i, resp in enumerate(history, 1):
        print(f"  {i}. {resp.query[:50]}... (置信度: {resp.confidence_score:.3f})")
    
    # 系统统计
    print("\n7. 系统统计...")
    system_stats = query_service.get_system_stats()
    print(f"  总查询数: {system_stats['total_queries']}")
    print(f"  向量存储: {system_stats['vector_store']}")
    
    print("\n" + "=" * 60)
    print("示例完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()


