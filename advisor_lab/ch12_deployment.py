"""第十二章：将智能投资顾问 v10 作为 LangSmith Agent Server 应用运行。"""

import asyncio
from functools import lru_cache, partial
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Lock

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from advisor_lab import ch04_tools as daily
from advisor_lab.ch02_profile import QUESTIONS
from advisor_lab.ch03_memory import chat
from advisor_lab.ch10_collaboration import collaboration_builder
from advisor_lab.ch11_portfolio import high_frequency_portfolio
from advisor_lab.notebook_setup import prepare_analysis

CHAPTER = Path(__file__).resolve().parents[1] / "chapter12"
MARKET_LOCK = Lock()  # BaoStock 在同一进程中共享登录连接。
INSTRUCTIONS = daily.TOOL_INSTRUCTIONS + """
按已确认的量化子任务执行。五分钟配置调用 high_frequency_portfolio。
最近日 RC 对应 latest，HAR-Cholesky 对应 har。若要求比较，两次调用只改变
covariance_source，分别报告样本截止日期、权重、金额、总敞口和次日日内波动率。
本金以元计，服务积分不是本金。不得把日内风险当作整个持有期的风险，
也不能由两列预测波动率的大小判断预测精度。高频工具不支持单股上限。
参数不全或约束不支持时说明原因，不自行补齐。不指定本地文件路径。
"""


def quantitative_chat(thread_id, user_input, *, model):
    """沿用第三章对话接口。临时行情只在本次已确认的量化任务内共享。"""
    with TemporaryDirectory(prefix="advisor-") as folder:
        for name in ("ashare_5min.csv", "ashare_5min.metadata.json"):
            source = CHAPTER / "data" / name
            if source.is_file():
                copyfile(source, Path(folder) / name)

        @wrap_tool_call
        def local_files(request, handler):
            call = request.tool_call
            path = str(Path(folder) / "daily.csv")
            # 由服务端指定路径，两个高频计算可复用同一份行情。
            paths = {
                "fetch_daily_data": {"output_csv": path},
                "classic_markowitz": {"csv_path": path},
                "dcc_garch_markowitz": {"csv_path": path},
                "high_frequency_portfolio": {"data_dir": folder},
            }
            if call["name"] not in paths:
                return handler(request)
            args = {**call["args"], **paths[call["name"]]}
            with MARKET_LOCK:
                return handler(request.override(tool_call={**call, "args": args}))

        agent = create_agent(
            model=model,
            tools=[daily.portfolio_return, daily.fetch_daily_data, daily.classic_markowitz,
                   daily.dcc_garch_markowitz, high_frequency_portfolio],
            system_prompt=INSTRUCTIONS,
            middleware=[local_files],
            name="quantitative_advisor",
        )
        return chat(thread_id, user_input, agent)


class Request(TypedDict):
    user_input: str


class ServiceState(Request, total=False):
    thread_id: str
    latest_input: str
    profile: dict
    path_trace: list[str]
    ctx: dict
    result: dict


def initialize(state: ServiceState, config: RunnableConfig) -> dict:
    """一个线程受理一份新委托。中断后的回答通过 Command 恢复。"""
    if state.get("thread_id"):
        raise ValueError("本线程已有委托。请恢复原任务，或新建线程提交另一份委托。")
    text = state.get("user_input", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请提供非空的客户请求。")
    return {
        "user_input": text.strip(), "latest_input": text.strip(),
        "thread_id": str(config["configurable"]["thread_id"]),
        "profile": dict.fromkeys(QUESTIONS), "path_trace": [],
    }


def build_service(model, fundamental_chain, *, checkpointer=None):
    """第十章协作图作为子图，继承父图的检查点和中断机制。"""
    chat_v3 = partial(quantitative_chat, model=model)
    advisor = collaboration_builder(model, chat_v3, fundamental_chain).compile()
    builder = StateGraph(ServiceState, input_schema=Request)
    builder.add_node("initialize", initialize)
    builder.add_node("advisor", advisor)
    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "advisor")
    builder.add_edge("advisor", END)
    return builder.compile(checkpointer=checkpointer, name="invest_advisor_v10")


@lru_cache(maxsize=1)
def _components():
    load_dotenv(CHAPTER.parent / ".env")
    model, _, _, fundamental_chain = prepare_analysis()
    return model, fundamental_chain


async def make_graph():
    """langgraph.json 的服务入口。由 Agent Server 管理持久化。"""
    model, fundamental_chain = await asyncio.to_thread(_components)
    return build_service(model, fundamental_chain)
