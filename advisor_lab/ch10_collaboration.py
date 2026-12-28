"""第十章的任务拆分、专业节点和协作图。"""
from functools import partial
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END
from pydantic import Field

from .ch05_workflow import (
    RouteResult as BaseRouteResult, ServicePlan as BaseServicePlan,
    build_analysis_chains,
)
from .ch06_rag import RAG_SERVICE_MENU
from .ch08_conversation import (
    ConversationState, after_confirm, build_profile_graph,
)
from .ch09_interrupts import ask_profile_node, confirm_plan_node


class RouteResult(BaseRouteResult):
    route: Literal["fundamental", "quantitative", "combined", "clarify"]
    fundamental_query: str = ""
    quantitative_query: str = ""


def build_router_chain(model):
    router_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """只规划本次任务，不执行分析。
    fundamental：财报、估值、行业或公告等材料解读。
    quantitative：组合方法解释、行情计算或权重优化。
    combined：明确同时要求上述两类服务，可以拆成两个子任务。
    clarify：需求不明确、超出范围或无法明确拆分。
    将基本面子任务写入fundamental_query，量化子任务写入quantitative_query。
    未选择的子任务填空字符串。每个子任务应能单独理解。
    保留指定的材料、股票代码、行情区间、复权方式和权重约束，不自行增加资产或参数。
    依据材料解释风险属于基本面分析，利用行情计算风险属于量化。
    画像只作背景，不能代替客户明确的本次任务。
    返回类别、分类理由和对应子任务。""",
            ),
            ("human", "客户：{name}\n本次分析任务：{query}"),
        ]
    )
    return router_prompt | model.with_structured_output(
        RouteResult, method="function_calling"
    )


class ServicePlan(BaseServicePlan):
    tasks: dict[str, str] = Field(default_factory=dict)


def build_service_plan(ctx: dict) -> ServicePlan:
    route = ctx["classification"]
    if route.route == "combined":
        name = "基本面与量化协同分析"
        fee = RAG_SERVICE_MENU["fundamental"]["fee"] + RAG_SERVICE_MENU["quantitative"]["fee"]
    else:
        service = RAG_SERVICE_MENU[route.route]
        name, fee = service["name"], service["fee"]

    tasks = {}
    if route.route in {"fundamental", "combined"}:
        tasks["fundamental"] = route.fundamental_query.strip()
    if route.route in {"quantitative", "combined"}:
        tasks["quantitative"] = route.quantitative_query.strip()
    if any(not query for query in tasks.values()):
        raise ValueError("子任务不明确，请重新描述本次需求")
    return ServicePlan(route=route.route, name=name, total_fee=fee, tasks=tasks)


def fundamental_node(state: ConversationState, *, fundamental_chain) -> dict:
    query = state.ctx["plan"].tasks["fundamental"]
    result = fundamental_chain.invoke({**state.ctx, "query": query})
    return {
        "result": {**state.result, "fundamental": result},
        "path_trace": ["fundamental"],
    }


def quantitative_node(state: ConversationState, *, quantitative_chain) -> dict:
    ctx = dict(state.ctx)
    ctx["query"] = ctx["plan"].tasks["quantitative"]
    return {
        "result": {
            **state.result,
            "quantitative": {"report": quantitative_chain.invoke(ctx)},
        },
        "path_trace": ["quantitative"],
    }


def after_fundamental(state: ConversationState) -> str:
    return (
        "quantitative"
        if state.ctx["plan"].route == "combined"
        else "summarize"
    )


def summarize_node(state: ConversationState) -> dict:
    result = dict(state.result)
    result["report"] = "\n\n".join(
        f"{title}：\n{result[key]['report']}"
        for key, title in [
            ("fundamental", "基本面解读"),
            ("quantitative", "量化分析"),
        ]
        if key in result
    )
    return {"result": result, "path_trace": ["summarize"]}


def router_node(state: ConversationState, *, router_chain) -> dict:
    classification = router_chain.invoke(state.ctx)
    return {"ctx": {**state.ctx, "classification": classification},
            "path_trace": ["router"]}


def service_plan_node(state: ConversationState) -> dict:
    return {"ctx": {**state.ctx, "plan": build_service_plan(state.ctx)},
            "path_trace": ["service_plan"]}


def clarify_node(state: ConversationState) -> dict:
    report = "请说明希望解读的材料或需要计算的问题；如两项都需要，请分别说明。"
    return {"result": {"report": report}, "path_trace": ["clarify"]}


def collaboration_builder(model, chat_v3, fundamental_chain):
    conversation_builder = build_profile_graph(model, ask_profile_node)
    quantitative_chain, _ = build_analysis_chains(chat_v3)
    router_chain = build_router_chain(model)
    conversation_builder.add_node("router", partial(router_node, router_chain=router_chain))
    conversation_builder.add_node("service_plan", service_plan_node)
    conversation_builder.add_node("confirm_plan", confirm_plan_node)
    conversation_builder.add_node(
        "fundamental",
        partial(fundamental_node, fundamental_chain=fundamental_chain),
    )
    conversation_builder.add_node(
        "quantitative",
        partial(quantitative_node, quantitative_chain=quantitative_chain),
    )
    conversation_builder.add_node(
        "clarify", clarify_node
    )
    conversation_builder.add_node("summarize", summarize_node)

    conversation_builder.add_edge("normalize", "router")
    conversation_builder.add_edge("router", "service_plan")
    conversation_builder.add_edge("service_plan", "confirm_plan")
    conversation_builder.add_conditional_edges(
        "confirm_plan",
        after_confirm,
        {"fundamental": "fundamental", "combined": "fundamental",
         "quantitative": "quantitative", "clarify": "clarify", END: END},
    )
    conversation_builder.add_conditional_edges(
        "fundamental", after_fundamental, ["quantitative", "summarize"]
    )
    conversation_builder.add_edge("quantitative", "summarize")
    for node in ["summarize", "clarify"]:
        conversation_builder.add_edge(node, END)
    return conversation_builder
