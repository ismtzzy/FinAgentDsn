"""第七章：以四个固定节点组织智能投资顾问 v6a。"""
from langgraph.graph import StateGraph, START, END
from .ch05_workflow import (
    build_analysis_chains, build_plan_executor, build_router_chain,
    build_service_plan, normalize_request,
)
from .ch06_rag import RAG_SERVICE_MENU

from pydantic import BaseModel, Field
from typing import Annotated
import operator


class FinancialAgentState(BaseModel):
    user_input: str = ""
    profile: dict = Field(default_factory=dict)
    thread_id: str = ""
    ctx: dict = Field(default_factory=dict)
    approved: bool = False
    result: dict = Field(default_factory=dict)
    path_trace: Annotated[list[str], operator.add] = Field(
        default_factory=list
    )


def normalize_node(state: FinancialAgentState) -> dict:
    ctx = normalize_request(
        {
            "user_input": state.user_input,
            "profile": state.profile,
            "thread_id": state.thread_id,
        }
    )
    return {"ctx": ctx, "path_trace": ["normalize"]}


def build_router_node(model):
    router_chain = build_router_chain(model)

    def router_node(state: FinancialAgentState) -> dict:
        ctx = dict(state.ctx)
        ctx["classification"] = router_chain.invoke(ctx)
        return {"ctx": ctx, "path_trace": ["router"]}

    return router_node


def service_plan_node(state: FinancialAgentState) -> dict:
    ctx = dict(state.ctx)
    ctx["plan"] = build_service_plan(ctx, service_menu=RAG_SERVICE_MENU)
    return {"ctx": ctx, "path_trace": ["service_plan"]}


def build_advisor_graph(model, chat_v3, fundamental_chain):
    """构建 v6a，返回可 invoke 或 stream 的图。"""
    router_node = build_router_node(model)
    quantitative_chain, clarify_chain = build_analysis_chains(chat_v3)
    execute_plan = build_plan_executor(
        fundamental_chain, quantitative_chain, clarify_chain, reject_processed=True,
    )

    def execute_node(state: FinancialAgentState) -> dict:
        ctx = dict(state.ctx)
        ctx["plan"] = ctx["plan"].model_copy()
        result = execute_plan(ctx, approved=state.approved)
        return {"ctx": ctx, "result": result, "path_trace": ["execute"]}

    builder = StateGraph(FinancialAgentState)
    builder.add_node("normalize", normalize_node)
    builder.add_node("router", router_node)
    builder.add_node("service_plan", service_plan_node)
    builder.add_node("execute", execute_node)

    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "router")
    builder.add_edge("router", "service_plan")
    builder.add_edge("service_plan", "execute")
    builder.add_edge("execute", END)
    return builder.compile()
