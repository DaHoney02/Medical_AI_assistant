# check_chunks.py
from vector_store import vector_store
from mysql_db import mysql

# 1. 先看有哪些知识库
print("=== 知识库列表 ===")
kb_list = mysql.get_all_kb()
kidlist = []
for kid, name in kb_list:
    print(f"ID: {kid} | 名称: {name}")
    kidlist.append(kid)
# 2. 填入你要查看的知识库 ID
KB_ID = kidlist[0]

# 3. 获取所有分块
db = vector_store.get_db(KB_ID)
chunks = db.get()

print(f"\n=== 知识库 {KB_ID} 共有 {len(chunks['documents'])} 个文档块 ===")

# 4. 遍历打印每个块
for i, (content, metadata) in enumerate(zip(chunks['documents'], chunks['metadatas'])):
    print(f"\n===== 块 {i+1} =====")
    print(f"来源: {metadata.get('source', '未知')}")
    print(f"页码: {metadata.get('page', '无')}")
    print(f"内容: {content[:500]}...")  # 前500字符