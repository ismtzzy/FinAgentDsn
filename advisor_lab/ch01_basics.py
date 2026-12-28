import os
from openai import OpenAI


def check_config():
    """检查 API 配置是否完整。

    返回:
        api_key: API 密钥字符串
        base_url: API 基础 URL
        model_name: 模型名称

    异常:
        EnvironmentError: 当 API_KEY 未设置时抛出
    """
    api_key = os.getenv("API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise EnvironmentError(
            "未检测到有效的 API_KEY。请在 .env 文件中设置：\n"
            "API_KEY=your_real_api_key"
        )
    base_url = os.getenv("BASE_URL", "https://api.openai.com/v1")
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    return api_key, base_url, model_name


def call_llm(messages, temperature=0.7):
    """调用大语言模型 API。

    参数:
        messages: 对话消息列表，格式为
                  [{"role": "system"/"user"/"assistant",
                    "content": "文本"}]
        temperature: 温度参数，控制输出随机性（0-2）

    返回:
        模型回复文本字符串
    """
    api_key, base_url, model_name = check_config()
    client = OpenAI(api_key=api_key, base_url=base_url)

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature
        )
        return response.choices[0].message.content
    except Exception as e:
        error_msg = str(e).lower()
        if "auth" in error_msg or "401" in error_msg:
            return "[错误] API Key 无效或已过期，请检查 .env 配置。"
        elif "rate" in error_msg or "429" in error_msg:
            return "[错误] API 调用频率超限，请稍后重试。"
        elif "timeout" in error_msg or "connect" in error_msg:
            return "[错误] 网络连接失败，请检查网络设置。"
        else:
            return f"[错误] API 调用失败：{e}"


SYSTEM_PROMPT = """你是一名智能投资顾问助理。你的职责是：
1. 了解客户的个人情况、投资目标和风险偏好
2. 提供基础的市场分析和投资建议
3. 在涉及具体投资决策时，提醒客户寻求持牌专业人士的意见

注意：你是一个教学系统原型，不应被视为可靠的真实投资建议来源。
所有历史表现不代表未来结果。"""


def chat(user_input, history=None):
    """多轮对话函数。

    参数:
        user_input: 用户输入文本
        history: 历史对话列表，首次对话时传入 None

    返回:
        (reply, updated_history) 元组
        reply: 模型回复文本
        updated_history: 更新后的历史对话列表
    """
    if history is None:
        history = []

    # 组装消息：系统提示 + 历史对话 + 当前输入
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history
        + [{"role": "user", "content": user_input}]
    )

    reply = call_llm(messages)

    # 更新历史记录
    updated_history = history + [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": reply}
    ]

    return reply, updated_history


CUSTOMER_INPUT = """你好，我叫林怡，今年35岁。
我目前有50万元可以用于投资，预计三年后可能需要购房。
我目前的投资偏向科技类ETF。
我想请你帮我：
1. 评估一下我的风险承受能力
2. 推荐一些适合我的投资方案
3. 如果有收费的高级分析功能，请先告诉我费用，不要自动使用。"""
