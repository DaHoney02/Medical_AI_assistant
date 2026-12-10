import os

import uuid
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
    context_precision,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from rag_chain import rag_chain
from mysql_db import mysql

# ---------- 配置 ----------
KB_NAME = "临床指南与药品说明书"  # 与MySQL中的名称一致
SESSION_ID = "medical_ragas_eval_session"

# ---------- 真实问题列表 ----------
questions = [
    "该药品说明书规定的适应症有哪些？",
    "该药品的推荐用量是什么？包括单次剂量、给药频次和给药途径",
    "该药品有什哪些禁忌症？哪些人群应当慎用？",
    "该药品可能引起哪些不良反应？其中有哪些需要重点关注？",
    "根据临床指南，对于该疾病的治疗有哪些推荐意见？请说明推荐依据"
]

# ---------- 参考答案（从年报中提取）----------
ground_truth = [
    "根据该药品说明书，适应证包括文档明确记载的相关疾病或症状。",

    "根据该药品说明书，用法用量应按照文档中规定的单次剂量、给药频次和给药途径执行。",

    "该药品说明书明确列出的禁忌证包括文档中所列的相关情况；慎用人群应以说明书的注意事项为准。",

    "该药品可能引起的不良反应应以说明书不良反应章节为准，重点关注其中明确标注的严重不良反应。",

    "临床指南中的治疗推荐意见应以对应指南的具体推荐内容、适用条件和推荐依据为准。"
]


# ---------- 辅助函数：获取知识库 ID ----------
def get_kb_id_by_name(kb_name):
    kbs = mysql.get_all_kb()
    for kid, name in kbs:
        if name == kb_name:
            return kid
    raise ValueError(f"知识库 '{kb_name}' 不存在，请先在前端创建并上传临床指南或药品说明书。")

def answer_with_docs(
    self,
    session_id,
    question,
    docs
):
    """
    使用已经检索出的 Document 生成答案。
    避免评估时重复检索。
    """

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    return self.rag_chain.invoke(
        {
            "input": question,
            "context": context
        },
        config={
            "configurable": {
                "session_id": session_id
            }
        }
    )

# ---------- 生成 answers 和 contexts（同步）----------
def generate_answers_and_contexts(
    kb_id,
    questions
):

    answers = []
    contexts = []

    for question in questions:

        # 1. 只检索一次
        docs = rag_chain.retrieve_docs(
            kb_id,
            question
        )

        # 2. 每个 Chunk 独立作为一个 Context
        context_list = [
            doc.page_content
            for doc in docs
        ]

        contexts.append(context_list)

        # 3. 每个评估问题使用独立 Session
        session_id = str(uuid.uuid4())

        # 4. 基于同一批检索结果生成答案
        answer = rag_chain.answer_with_docs(
            session_id,
            question,
            docs
        )

        answers.append(answer)

    return answers, contexts

# ---------- 主评估流程（同步）----------
def main():
    # 1. 获取知识库 ID
    kb_id = get_kb_id_by_name(KB_NAME)
    print(f"使用知识库：{KB_NAME} (ID: {kb_id})")

    # 2. 生成真实的 answers 和 contexts
    print("正在生成答案和检索上下文...")
    answers, contexts = generate_answers_and_contexts(kb_id, questions)

    # 3. 构建 Dataset
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truth
    }
    dataset = Dataset.from_dict(data)

    # 4. 初始化评估用的 LLM 和 Embeddings（使用阿里云 DashScope）
    llm = ChatOpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen4-max",
        temperature=0.1
    )
    embeddings = DashScopeEmbeddings(
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
        model="text-embedding-v3"
    )
    llm_wrapper = LangchainLLMWrapper(llm)
    embeddings_wrapper = LangchainEmbeddingsWrapper(embeddings)

    # 5. 执行评估
    print("正在评估...")
    result = evaluate(
        dataset=dataset,
        llm=llm_wrapper,
        embeddings=embeddings_wrapper,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        raise_exceptions=False
    )

    # 6. 保存结果
    df = result.to_pandas()
    print(df)
    df.to_csv("ragas_eval_real_2019.csv", index=True)
    print("评估完成，结果已保存至 ragas_eval_real_2019.csv")


if __name__ == "__main__":
    main()