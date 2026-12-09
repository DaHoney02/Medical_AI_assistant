# document_loader.py
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import *
import fitz
import pandas as pd
import os
from loguru import logger


# 项目的完整链路：文件->DocumentProcessir(加载+分块)->Embedding模型(向量化)->向量数据库(存储)->检索召回->LLM问答

#第一阶段：文档加载&切块
#核心功能：解析本地文件、提取文件+表格、文档切片、封装langchain标准文档对象，最后可被外部直接调用
class DocumentProcessor:
    def __init__(self): #构造函数
        # 文档分割器  初始化
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]  #分割优先级 从大到小
        )

#入口方法
    def load_file(self, file_path, original_filename=None):
        """加载并切分文档，original_filename用于元数据中的source"""
        try:
            # PDF财务文档专用解析
            if file_path.endswith(".pdf"):
                return self._load_pdf(file_path, original_filename)
            # 通用文档加载
            loader = UnstructuredFileLoader(file_path)
            docs = loader.load()
            # 更新元数据中的source为原始文件名
            for doc in docs:
                doc.metadata["source"] = original_filename if original_filename else file_path
            return self.text_splitter.split_documents(docs)
        except Exception as e:
            logger.error(f"文件加载失败：{e}")
            return []

    def _load_pdf(self, file_path, original_filename=None):
        """财务PDF专用解析（表格+文本），使用原始文件名作为source"""
        docs = []
        doc = fitz.open(file_path)  #打开PDF文档
        for page_num, page in enumerate(doc):  #遍历每一页page
            text = page.get_text()  #get_text（）提取页面纯文本
            # 提取表格
            try:
                tables = page.find_tables()    #find_tables（）识别页面所有表格
                for table in tables:
                    df = table.to_pandas()  #PDF表格->pandas数据表  转换
                    text += "\n表格数据：\n" + df.to_string()  #表格转字符串，拼接到原文本后
            except:
                pass
            # 添加元数据
            from langchain_core.documents import Document
            docs.append(Document(   #Document（）手动构造Document对象
                page_content=text,  #文本+表格字符串
                metadata={
                    "source": original_filename if original_filename else file_path,
                    "page": page_num + 1,  #页码
                    "type": "financial_pdf"  #标记文档类型，后续做分类过滤
                }
            ))
        return self.text_splitter.split_documents(docs)  #执行文本分块

processor = DocumentProcessor()