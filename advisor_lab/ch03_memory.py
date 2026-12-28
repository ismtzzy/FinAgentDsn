from .ch01_basics import SYSTEM_PROMPT
from langchain_core.messages import HumanMessage


from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

def thread_config(thread_id):
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("会话标识不能为空")
    return {"configurable": {"thread_id": thread_id}}

CHAT_INSTRUCTIONS = SYSTEM_PROMPT + """
请结合本轮输入与对话历史，用中文自然交流。
客户明确修改信息后，以最新说法回答；区分假设与实际修改。
尚未提供或当前上下文中找不到的信息，不要猜测。
"""


def chat(thread_id, user_input, agent):
    config = thread_config(thread_id)
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("客户输入不能为空")
    result = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]}, config
    )
    return result["messages"][-1].content

def get_messages(agent, thread_id):
    state = agent.get_state(thread_config(thread_id))
    return state.values.get("messages", [])
