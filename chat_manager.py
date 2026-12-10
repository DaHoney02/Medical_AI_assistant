
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import RedisChatMessageHistory

from config import REDIS_URL, MEMORY_WINDOW


class ChatManager:

    def __init__(self):
        self.memory_k = MEMORY_WINDOW

    def get_history(self, session_id: str):
        """
        根据 Session ID 获取 Redis 历史消息。
        """

        if not session_id:
            raise ValueError("Session ID 不能为空")

        # RedisChatMessageHistory 持久化对话历史
        return RedisChatMessageHistory(
            session_id=session_id,
            url=REDIS_URL,
            ttl=86400 * 7
        )

    def wrap_chain(self, chain):
        """
        为 LCEL 链增加多轮对话能力。
        """
        # 将历史消息接入LCEL链
        return RunnableWithMessageHistory(
            chain,
            self.get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
        )


chat_manager = ChatManager()
