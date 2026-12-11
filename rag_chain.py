from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from langchain_openai import ChatOpenAI
from models import get_ali_model_client
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from vector_store import vector_store
from chat_manager import chat_manager
from config import *

from loguru import logger

"""
1.上传文档分块--- 完成了
2.存储 ---完成了
3.检索--- 提示词，检索方法（混合检索，重排序，上下文压缩过滤），llm

"""
class RAGChain:
    def __init__(self):
        self.llm = get_ali_model_client(
            model=LLM_MODEL,
            temperature=0.1
        )
        # 初始化提示词模版
        self.prompt=self._get_medical_prompt()

        #构建基础链：提示词-》LLM-》字符串解析器
        self.base_chain = self.prompt | self.llm | StrOutputParser()

        #包装链：支持多轮对话存储
        self.rag_chain = chat_manager.wrap_chain(self.base_chain)

        #  缓存各知识库的BM25检索器
        self.retrieve_cache={}

        # 初始化阿里重排序模型，作为上下文压缩器（保留前5个最相关文档）
        # self.reranker = get_ali_rerank(top_n=5)

    def _get_medical_prompt(self):
        return ChatPromptTemplate.from_messages([
            ("system",
             """
             你是一名医学文献与药品说明书智能问答助手。
             
             你的任务是根据提供的临床指南、药品说明书及医学文献，回答用户提出的医学问题。
             
             【核心规则】
             1.只能依据提供的文档上下文回答。
             2.不得编造药评剂量、适应症、禁忌症及不良反应。
             3.如果文档没有相关信息，明确说明当前资料不足。
             4.对于药物剂量，尽量保留剂量数值、单位、给药频次、给药途径及使用人群。
             5.不得混淆不同药品规格、不同指南版本内容。
             6.如果多个文档存在不同意见，应分别说明来源，不得擅自将不同意见合并为统一结论。
             7.区分临床指南推荐意见与药品说明书内容。
             8.回答应准确、严谨、简洁。
             
             【医疗安全】
             本系统用于医学资料检索与信息辅助
             不能代替医生诊断、处方和临床诊断
             
             【参考文档】
             {content}
             """
           ),
            MessagesPlaceholder(variable_name="chat_history",n_messages=MEMORY_WINDOW),
            ("human", "{input}")
        ])

    def _get_hybrid_retriever(self, kb_id):
        """获取知识库混合检索器：Chroma 向量检索 + BM25 关键词检索"""

        # 1. 优先使用缓存
        if kb_id in self.retrieve_cache:
            return self.retrieve_cache[kb_id]

        db = vector_store.get_db(kb_id)

        # 2. 从 Chroma 获取文档和元数据
        result = db.get(
            include=["documents", "metadatas"]
        )

        texts = result.get("documents") or []
        metadatas = result.get("metadatas") or []

        if not texts:
            logger.warning(f"知识库没有文档：{kb_id}")
            return db.as_retriever(
                search_kwargs={"k": 8}
            )

        # 3. 重建 Document，保留元数据
        documents = [
            Document(
                page_content=text,
                metadata=metadata or {}
            )
            for text, metadata in zip(texts, metadatas)
        ]

        # 4. Chroma 向量检索器
        chroma_retriever = db.as_retriever(
            search_kwargs={"k": 8}
        )

        # 5. BM25 关键词检索器
        bm25_retriever = BM25Retriever.from_documents(
            documents
        )
        bm25_retriever.k = 8

        # 6. 混合检索
        hybrid_retriever = EnsembleRetriever(
            retrievers=[
                chroma_retriever,
                bm25_retriever
            ],
            weights=[0.7, 0.3]
        )

        # 7. 缓存
        self.retrieve_cache[kb_id] = hybrid_retriever

        logger.info(
            f"混合检索器构建成功：知识库 {kb_id}，"
            f"文档片段数 {len(documents)}"
        )

        return hybrid_retriever
    # def _get_compressed_retriever(self, kb_id):
    #     """包装后的压缩检索器（自动重排序）"""
    #     base_retriever = self._get_hybrid_retriever(kb_id)
    #     compressed_retriever = ContextualCompressionRetriever(  #上下文压缩检索器
    #         base_compressor=self.reranker,   # 阿里重排序模型作为压缩器
    #         base_retriever=base_retriever
    #     )
    #     return compressed_retriever

    def inval_ret_cacha(self,kb_id):
        """知识库更新后清理对应BM25缓存"""
        self.retrieve_cache.pop(kb_id,None)

    def retrieve_docs(self,kb_id,query):
        """返回检索到的Document列表"""
        retriever=self._get_hybrid_retriever(kb_id)
        docs=retriever.invoke(query)
        return docs

    def retrieve(self, kb_id, query):
        """返回检索并重排序后的上下文字符串"""

        docs=self.retrieve_docs(kb_id,query)
        return  "\n\n".join(doc.page_content for doc in docs)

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
       医学问答：
       1.检索文档
       2.组装上下文
       3.提取应用
       4.流式生成答案
        """

        # 1.检索文档
        docs=self.retrieve_docs(kb_id,question)

        # 2.组装上下文
        content="\n\n".join(doc.page_content for doc in docs)

        # 3.提取引用
        citations=[]
        for doc in docs:
            metadata=doc.metadata or {}
            citations.append({
                "content":doc.page_content[:300],
                "source":metadata.get("source","未知文件"),
                "page":metadata.get("page","")
            })

        # 4.流式生成答案
        response=self.rag_chain.stream(
            {
            "input":question,
            "content":content
            },
            config={
                "configurable":{
                    "session_id":session_id
                }
            }
        )
        return response,citations

rag_chain = RAGChain()