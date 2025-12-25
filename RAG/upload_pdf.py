"""
上传PDF文件示例

演示如何上传PDF文件到RAG系统
"""

from langchain_rag import DocumentService, QueryService
import os


def upload_pdf_example():
    """上传PDF文件示例"""
    
    print("=" * 60)
    print("📄 PDF文件上传示例")
    print("=" * 60)
    
    # 1. 初始化服务
    print("\n1️⃣ 初始化服务...")
    doc_service = DocumentService()
    query_service = QueryService(doc_service)
    print("   ✓ 服务初始化完成\n")
    
    # 2. 上传PDF文件
    print("2️⃣ 上传PDF文件...")
    
    # 方式1: 上传单个PDF文件
    # 请将下面的路径替换为你的PDF文件路径
    pdf_file = "D:/Users/HBX/RAG/hbx(1).pdf"  # 请修改为你的PDF文件路径
    
    # 示例：如果test_documents目录下有PDF文件
    # pdf_file = "test_documents/your_file.pdf"

    if os.path.exists(pdf_file):
        try:
            print(f"   正在上传: {pdf_file}")
            doc_id = doc_service.upload_document(pdf_file)
            print(f"   ✓ PDF上传成功！")
            print(f"   文档ID: {doc_id}")
            print(f"   文档ID（前8位）: {doc_id[:8]}...\n")
        except Exception as e:
            print(f"   ✗ 上传失败: {str(e)}\n")
    else:
        print(f"   ⚠ 文件不存在: {pdf_file}")
        print("   提示: 请修改pdf_file变量为你的PDF文件路径\n")
    
    # 方式2: 批量上传多个PDF文件
    print("3️⃣ 批量上传PDF文件（可选）...")
    pdf_files = [
        "path/to/file1.pdf",  # 请修改为你的PDF文件路径
        "path/to/file2.pdf",  # 请修改为你的PDF文件路径
        # 可以添加更多PDF文件
    ]
    
    # 过滤出存在的文件
    existing_files = [f for f in pdf_files if os.path.exists(f)]
    
    if existing_files:
        try:
            print(f"   正在批量上传 {len(existing_files)} 个PDF文件...")
            doc_ids = doc_service.batch_upload_documents(existing_files)
            print(f"   ✓ 成功上传 {len(doc_ids)} 个PDF文件")
            for i, doc_id in enumerate(doc_ids, 1):
                print(f"     文件{i} ID: {doc_id[:8]}...")
        except Exception as e:
            print(f"   ✗ 批量上传失败: {str(e)}")
    else:
        print("   ⚠ 没有找到可用的PDF文件")
        print("   提示: 请修改pdf_files列表中的文件路径\n")
    
    # 3. 查看已上传的文档
    print("\n4️⃣ 查看已上传的文档...")
    documents = doc_service.list_documents()
    if documents:
        print(f"   共 {len(documents)} 个文档:")
        for doc in documents:
            print(f"   - {os.path.basename(doc['source'])}")
            print(f"     ID: {doc['id'][:8]}..., 块数: {doc['chunk_count']}")
    else:
        print("   (还没有上传任何文档)")
    
    # 4. 测试查询
    if documents:
        print("\n5️⃣ 测试查询...")
        query = "文档的主要内容是什么？"
        print(f"   问题: {query}")
        
        try:
            response = query_service.answer_query(query)
            print(f"   回答: {response.answer[:200]}...")
            print(f"   置信度: {response.confidence_score:.3f}")
        except Exception as e:
            print(f"   ✗ 查询失败: {str(e)}")
    
    print("\n" + "=" * 60)
    print("✨ 完成！")
    print("=" * 60)


if __name__ == "__main__":
    upload_pdf_example()

