
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_openai import ChatOpenAI
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import redis
import hashlib
import os
from vector_store import vector_store
from chat_manager import chat_manager
from config import *
from models import get_ali_rerank   # 导入阿里重排序模型工厂

#为了在同样问题重复查询时，直接返回缓存结果，避免重复向量检索和重排序
redis_client = redis.from_url(REDIS_URL)  #redis缓存初始化  from_url（）自动解析URL

"""
1.上传文档分块--- 完成了
2.存储 ---完成了
3.检索--- 提示词，检索方法（混合检索，重排序，上下文压缩过滤），llm

"""
class RAGChain:
    def __init__(self):
        self.llm = ChatOpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model='qwen-max',
            temperature=0.1
        )
        #初始化提示词模版
        self.prompt = self._get_finance_prompt()
        #构建基础链：提示词-》LLM-》字符串解析器
        self.base_chain = self.prompt | self.llm | StrOutputParser()
        #包装链：支持多轮对话存储
        self.rag_chain = chat_manager.wrap_chain(self.base_chain)

        # 初始化阿里重排序模型，作为上下文压缩器（保留前5个最相关文档）
        # self.reranker = get_ali_rerank(top_n=5)

    def _get_finance_prompt(self):
        return ChatPromptTemplate.from_messages([
            ("system", """你是专业财务分析师，仅依据提供的文档回答问题。
文档片段：{context}
要求：准确、严谨、简洁，无信息时明确说明"""),
            ("placeholder", "{chat_history}"),
            ("human", "{input}")
        ])

    def _get_hybrid_retriever(self, kb_id):
        """原来的混合检索器：向量检索+BM25关键词检索"""
        db = vector_store.get_db(kb_id)
        docs = db.get()["documents"]  #提取知识库所有文档的原始文本列表  get()返回一个包含内容的字典
        if not docs:
            return db.as_retriever()
        chroma_ret = db.as_retriever(search_kwargs={"k": 8})   # 多召回一些，供重排序选择
        bm25_ret = BM25Retriever.from_texts(docs)
        bm25_ret.k = 8
        return EnsembleRetriever(
            retrievers=[chroma_ret, bm25_ret],
            weights=[0.7, 0.3]
        )

    # def _get_compressed_retriever(self, kb_id):
    #     """包装后的压缩检索器（自动重排序）"""
    #     base_retriever = self._get_hybrid_retriever(kb_id)
    #     compressed_retriever = ContextualCompressionRetriever(  #上下文压缩检索器
    #         base_compressor=self.reranker,   # 阿里重排序模型作为压缩器
    #         base_retriever=base_retriever
    #     )
    #     return compressed_retriever

    def retrieve(self, kb_id, query):
        """返回检索并重排序后的上下文字符串，带缓存"""
        cache_key = f"rag:{kb_id}:{hashlib.md5(query.encode()).hexdigest()}"  #对查询文本做MD5哈希，避免查询文本过长导致缓存key过长
        if redis_client.exists(cache_key):
            return redis_client.get(cache_key).decode()  #decode（）字符串->普通字符串

        # 使用压缩检索器（自动重排序）
        # compressed_retriever = self._get_compressed_retriever(kb_id)
        compressed_retriever = self._get_hybrid_retriever(kb_id)
        docs = compressed_retriever.invoke(query)   # 返回重排序后的文档列表
        context = "\n".join([d.page_content for d in docs])
        # 保存到缓存
        redis_client.setex(cache_key, CACHE_TTL, context)
        return context

    def chat(self, kb_id, session_id, question):
        """流式问答方法"""
        context = self.retrieve(kb_id, question)   #获取上下文
        response = self.rag_chain.stream(  #stream（）流式调用：按token流式返回  ----invoke():一次返回完整结果
            {"input": question,
             "context": context,
             "chat_history": []
             },
             config={"configurable": {"session_id": session_id}}  #session_id：用于会话管理的id
        )
        for token in response:
            yield str(token)  #循环每次产出一个片段，函数挂起暂停，外部迭代一次才走一轮

    def chat_with_citations(self, kb_id, session_id, question):
        """
        带引用的问答方法（方便前端展示引用）
        返回 (answer_generator, citations_list)
        - answer_generator: 生成答案 token 的生成器
        - citations_list: 重排序后保留的文档片段列表，每个元素为 dict {content, source, page}
        """
        # 1. 使用压缩检索器获取重排序后的文档
        # compressed_retriever = self._get_compressed_retriever(kb_id)
        compressed_retriever = self._get_hybrid_retriever(kb_id)

        docs = compressed_retriever.invoke(question)

        # 2. 构建上下文和引用
        context = "\n".join([d.page_content for d in docs])
        citations = []
        for doc in docs:
            citations.append({
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "source": doc.metadata.get("source", "未知文件"),
                "page": doc.metadata.get("page", "")
            })

        # 3. 生成答案流
        response = self.rag_chain.stream(
            {"input": question,
             "context": context,
             "chat_history": []
             },
            config={"configurable": {"session_id": session_id}}
        )
        return response, citations


rag_chain = RAGChain()