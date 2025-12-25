"""
Flask API 测试脚本 - 问答功能测试
"""

import requests
import json

BASE_URL = "http://localhost:5000/api"


def test_query(question: str):
    """测试问答接口"""
    print("\n" + "="*60)
    print("测试问答接口")
    print("="*60)
    
    data = {
        "query": question,
        "top_k": 3,
        "top_n": 1
    }
    
    try:
        response = requests.post(f"{BASE_URL}/query", json=data)
        print(f"状态码: {response.status_code}")
        result = response.json()
        
        if result.get('success'):
            print(f"\n✅ 查询成功")
            print(f"问题: {result['data']['query']}")
            print(f"\n答案:")
            print(f"  {result['data']['answer']}")
            print(f"\n来源文档:")
            if result['data']['source']:
                print(f"  文件: {result['data']['source']['source']}")
                print(f"  内容片段: {result['data']['source']['content'][:200]}...")
            print(f"\n置信度: {result['data']['confidence_score']:.3f}")
            print(f"处理时间: {result['data']['processing_time']}秒")
        else:
            print(f"\n❌ 查询失败: {result.get('message', '未知错误')}")
        
        return result.get('success', False)
    except requests.exceptions.ConnectionError:
        print("\n❌ 无法连接到API服务，请确保服务已启动")
        print("启动命令: python app.py")
        return False
    except Exception as e:
        print(f"\n❌ 测试出错: {str(e)}")
        return False


def main():
    """主测试函数"""
    print("="*60)
    print("RAG知识库问答机器人 API 测试")
    print("="*60)
    print(f"API地址: {BASE_URL}")
    print("\n提示: 请确保API服务已启动 (python app.py)")
    
    # 测试问答
    print("\n" + "="*60)
    print("问答功能测试")
    print("="*60)
    
    question = input("\n请输入问题（留空使用默认问题）: ").strip()
    if not question:
        question = "文档的主要内容是什么？"
    
    test_query(question)
    
    print("\n" + "="*60)
    print("✅ 测试完成")
    print("="*60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n测试已取消")
