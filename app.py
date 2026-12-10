# app.py
import gradio as gr
import uuid
from vector_store import vector_store
from document_loader import processor
from rag_chain import rag_chain
from mysql_db import mysql
from loguru import logger



# ---------- 知识库操作 ----------

def upload_file(kb_name, file):
    """上传文档到选中的知识库（如果知识库不存在则自动创建）"""

    # 1. 检查输入
    if not kb_name:
        return "请先选择或输入知识库名称"

    if file is None:
        return "请选择文件"

    # 2. 获取原始文件名
    original_filename = (
        file.orig_name if hasattr(file, "orig_name") else file.name
    )

    try:
        # 3. 查询知识库是否存在
        kbs = mysql.get_all_kb()

        kb_id = next(
            (kid for kid, name in kbs if name == kb_name),
            None
        )

        # 4. 不存在时创建知识库
        if not kb_id:
            kb_id = str(uuid.uuid4())
            mysql.insert_kb(kb_id, kb_name)

            logger.info(
                f"自动创建知识库：{kb_name} (id={kb_id})"
            )

        # 5. 解析文档
        docs = processor.load_file(
            file.name,
            original_filename
        )

        if not docs:
            return "文件解析失败或内容为空"

        # 6. 写入 Chroma 向量库
        count = vector_store.add_documents(kb_id, docs)

        # 7. 保存文档元数据到 MySQL
        mysql.insert_doc(
            str(uuid.uuid4()),
            kb_id,
            original_filename
        )

        # 8. 清除该知识库旧的 BM25 检索器缓存
        rag_chain.inval_ret_cacha(kb_id)

        logger.info(
            f"文档上传成功：{original_filename}，"
            f"知识库：{kb_name}，片段数：{count}"
        )

        # 9. 返回上传结果
        return f"上传成功，共 {count} 个片段（知识库：{kb_name}）"

    except Exception as e:
        logger.exception(f"文档上传失败：{e}")
        return f"文档上传失败：{str(e)}"


def delete_kb(kb_name):
    """删除选中的知识库（数据库 + 向量库）"""
    if not kb_name:
        return "请先选择要删除的知识库"
    kbs = mysql.get_all_kb()
    kb_id = None
    for kid, name in kbs:
        if name == kb_name:
            kb_id = kid
            break
    if not kb_id:
        return "知识库不存在，请刷新后重试"

    # 1.删除Chroma
    vector_dele=vector_store.delete_kb(kb_id)
    if not vector_dele:
        return "向量库删除失败，未继续删除数据库记录"

    # 2.删除MYSQL
    mysql_dele=mysql.delete_kb(kb_id)
    if not mysql_dele:
        return  "MYSQL删除失败，请检查并执行数据补偿"

    # 3.清除检查器缓存
    rag_chain.inval_ret_cacha(kb_id)

    logger.info(f"已删除知识库：{kb_name} (id={kb_id})")
    return f"已删除知识库：{kb_name}"


def get_kb_list():
    """获取所有知识库名称列表"""
    kbs = mysql.get_all_kb()
    logger.info(f"当前知识库列表：{kbs}")
    return [name for _, name in kbs]


# ---------- 对话逻辑 ----------
def chat_response(kb_name, message, history,session_id):
    """
    医学问答回调
    session_id:当前Gradio会话独立ID
    """
    if not message:
        return history

    if history is None:
        history = []

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})
    yield history

    # 获取知识库 ID
    kb_id = None
    for k_id, name in mysql.get_all_kb():
        if name == kb_name:
            kb_id = k_id
            break

    if not kb_id:
        history[-1]["content"] = "请先选择有效知识库"
        yield history
        return

    full_answer = ""
    try:
        # 调用带引用的方法
        resp_gen, citations = rag_chain.chat_with_citations(kb_id, session_id, message)
        # 流式输出
        for chunk in resp_gen:
            full_answer += str(chunk)
            history[-1]["content"] = full_answer
            yield history

        # 生成引用文本
        if citations:
            ref_text = "\n\n---\n**参考来源：**\n"
            for i, cit in enumerate(citations, 1):
                page=cit.get("page")
                page_info = f" 第{page}页" if page else ""
                ref_text += f"\n{i}. **{cit['source']}**{page_info}\n   > {cit['content']}\n"
            # 将引用追加到答案末尾
            history[-1]["content"] = full_answer + ref_text
            yield history
        else:
            # 没有引用时，确保已输出完整答案
            yield history

    except Exception:
        logger.exception("医学问答执行失败")
        history[-1]["content"] = "当前问答服务暂时出现异常，请稍后重试"
        yield history

# ---------- Gradio 界面 ----------
with gr.Blocks(title="临床指南与药品说明书智能问答助手") as demo:

    gr.Markdown("# 临床指南与药品说明书智能问答助手")

    session_state=gr.State(value=lambda : str(uuid.uuid4()))

    with gr.Row():
        with gr.Column(scale=1):
            kb_select = gr.Dropdown(
                label="选择医学知识库",
                choices=get_kb_list(),
                interactive=True,
                allow_custom_value=True  # 允许手动输入
            )
            file_upload = gr.File(label="上传医学文档", file_types=[".pdf", ".txt", ".docx"])
            upload_btn = gr.Button("上传医学文档")
            delete_btn = gr.Button("删除知识库", variant="stop")
            refresh_btn = gr.Button("刷新知识库列表")
            result_msg = gr.Textbox(label="操作结果", interactive=False, lines=3)

        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=600)
            msg = gr.Textbox(label="医学问题咨询", placeholder="例如：该药品的适应症、用法用量及禁忌症有哪些？")
            clear_btn = gr.Button("清空对话")

    # 事件绑定
    upload_btn.click(
        upload_file,
        inputs=[kb_select, file_upload],
        outputs=result_msg
    ).then(
        lambda: gr.update(choices=get_kb_list()),
        outputs=kb_select
    )

    delete_btn.click(
        delete_kb,
        inputs=kb_select,
        outputs=result_msg
    ).then(
        lambda: gr.update(choices=get_kb_list()),
        outputs=kb_select
    )

    refresh_btn.click(
        lambda: gr.update(choices=get_kb_list()),
        outputs=kb_select
    )

    msg.submit(
        chat_response,
        inputs=[kb_select, msg, chatbot,session_state],
        outputs=chatbot
    ).then(
        lambda: "", None, msg
    )

    clear_btn.click(lambda: [], None, chatbot, queue=False)

    # 页面加载时自动刷新知识库列表
    demo.load(
        lambda: gr.update(choices=get_kb_list()),
        outputs=kb_select
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860)