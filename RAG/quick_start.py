"""
RAG系统快速开始指南

最简单的使用示例
"""

from langchain_rag import DocumentService, QueryService


def quick_start():
    """快速开始示例"""
    
    print("🚀 RAG系统快速开始\n")
    
    # 1. 初始化服务
    print("1️⃣ 初始化服务...")
    doc_service = DocumentService()
    query_service = QueryService(doc_service)
    print("   ✓ 服务初始化完成\n")
    
    # 2. 上传文档（请替换为你的文档路径）
    print("2️⃣ 上传文档...")
    print("   提示: 支持PDF、Word、文本、Markdown等格式")
    
    # 示例1: 上传PDF文件
    # pdf_file = "path/to/your/document.pdf"  # 请修改为你的PDF文件路径
    # doc_id = doc_service.upload_document(pdf_file)
    
    # 示例2: 上传文本文件
    try:
        doc_id = doc_service.upload_document("test_documents/sample.txt")
        print(f"   ✓ 文档上传成功，ID: {doc_id[:8]}...\n")
    except Exception as e:
        print(f"   ✗ 文档上传失败: {str(e)}")
        print("   提示: 请确保文件存在，或修改文件路径\n")
        print("   示例: doc_service.upload_document('path/to/your/file.pdf')\n")
        return
    
    # 3. 查询
    print("3️⃣ 执行查询...")
    query = "文档的主要内容是什么？"
    print(f"   问题: {query}")
    
    try:
        response = query_service.answer_query(query)
        print(f"   回答: {response.answer}\n")
        print(f"   ✓ 查询完成 (置信度: {response.confidence_score:.3f})\n")
    except Exception as e:
        print(f"   ✗ 查询失败: {str(e)}\n")
    
    print("✨ 完成！")


if __name__ == "__main__":
    quick_start()


