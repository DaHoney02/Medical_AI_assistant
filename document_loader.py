
import os
import fitz

from loguru import logger

from langchain_core.documents import Document
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP

class DocumentProcessor:

    def __init__(self):

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=[
                "\n\n",
                "\n",
                " ",
                ""
            ]
        )

    def load_file(
        self,
        file_path,
        original_filename=None
    ):
        """
        加载医学文档并进行文本切分。
        支持 PDF、TXT、DOCX。
        """

        if not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"文件不存在：{file_path}"
            )

        filename = (
            original_filename
            or os.path.basename(file_path)
        )

        suffix = os.path.splitext(
            filename
        )[1].lower()

        try:

            if suffix == ".pdf":

                docs = self._load_pdf(
                    file_path,
                    filename
                )

            elif suffix in [".txt", ".docx"]:

                loader = UnstructuredFileLoader(
                    file_path
                )

                docs = loader.load()

                for doc in docs:

                    doc.metadata.update({
                        "source": filename,
                        "type": "medical_document"
                    })

            else:

                raise ValueError(
                    f"不支持的文件类型：{suffix}"
                )

            if not docs:
                raise ValueError(
                    "文档没有提取到有效内容"
                )

            # 文档切分
            chunks = self.text_splitter.split_documents(
                docs
            )

            # 增加 Chunk 索引
            for index, chunk in enumerate(chunks):

                chunk.metadata["chunk_index"] = index

            logger.info(
                f"文档解析成功：{filename}，"
                f"共 {len(chunks)} 个 Chunk"
            )

            return chunks

        except Exception:

            logger.exception(
                f"医学文档解析失败：{filename}"
            )

            raise

    def _load_pdf(
        self,
        file_path,
        original_filename=None
    ):
        """
        PDF 文档解析：
        提取页面文本、表格以及来源信息。
        """

        docs = []

        filename = (
            original_filename
            or os.path.basename(file_path)
        )

        # 使用上下文管理器自动关闭 PDF
        with fitz.open(file_path) as pdf:

            for page_num, page in enumerate(pdf):

                # 提取页面文本
                text = page.get_text("text")

                # 提取表格
                try:

                    tables = page.find_tables()

                    for table in tables:

                        df = table.to_pandas()

                        table_text = df.to_string(
                            index=False
                        )

                        text += (
                            "\n\n表格数据：\n"
                            + table_text
                        )

                except Exception as e:

                    logger.warning(
                        f"第 {page_num + 1} 页表格解析失败：{e}"
                    )

                # 跳过没有有效文本的页面
                if not text.strip():

                    logger.warning(
                        f"PDF 第 {page_num + 1} 页没有提取到文本"
                    )

                    continue

                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_num + 1,
                            "type": "medical_pdf"
                        }
                    )
                )

        if not docs:

            raise ValueError(
                "PDF 没有提取到有效文本"
            )

        return docs

processor = DocumentProcessor()
