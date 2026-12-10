
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from config import *
from loguru import logger


class OptimizedChroma:
    """医学文档向量存储管理"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

            # 初始化持久化客户端
            cls._instance.client = chromadb.PersistentClient(
                path=CHROMA_PERSIST_DIR
            )

            # 初始化 Embedding 模型
            cls._instance.embedding = DashScopeEmbeddings(
                dashscope_api_key=DASHSCOPE_API_KEY,
                model=EMBEDDING_MODEL
            )

        return cls._instance

    def get_db(self, kb_id):
        """获取指定知识库的向量集合"""

        if not kb_id:
            raise ValueError("知识库 ID 不能为空")

        db = Chroma(
            client=self.client,
            collection_name=kb_id,
            embedding_function=self.embedding,
        )

        return db

    def add_documents(self, kb_id, docs):
        """批量添加文档切片并自动向量化"""

        if not docs:
            logger.warning("没有可入库的文档片段")
            return 0

        db = self.get_db(kb_id)

        try:
            db.add_documents(docs)

            logger.info(
                f"医学文档向量化完成，"
                f"知识库：{kb_id}，共 {len(docs)} 个片段"
            )

            return len(docs)

        except Exception:
            logger.exception(
                f"医学文档向量化失败，知识库：{kb_id}"
            )
            raise

    def collection_exists(self,kb_id):
        """检查Chroma Collection 是否存在"""
        try:
            self.client.get_collection(kb_id)
            return True
        except Exception:
            return  False

    def delete_kb(self, kb_id):
        """删除指定知识库的向量集合"""

        if not kb_id:
            raise ValueError("知识库 ID 不能为空")

        try:
            self.client.delete_collection(kb_id)

            logger.info(
                f"删除医学知识库向量集合成功：{kb_id}"
            )
            return True

        except Exception:
            logger.exception(
                f"删除医学知识库向量集合失败：{kb_id}"
            )
            return False


# 全局共享实例
vector_store = OptimizedChroma()
