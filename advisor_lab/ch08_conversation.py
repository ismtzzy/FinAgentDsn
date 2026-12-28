"""第八章的对话状态、画像提取、服务确认与分析节点。"""

import json
from functools import partial

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .ch01_basics import SYSTEM_PROMPT
from .ch02_profile import ClientRequest, QUESTIONS
from .ch05_workflow import build_analysis_chains
from .ch07_graph import FinancialAgentState, build_router_node, normalize_node, service_plan_node


class ConversationState(FinancialAgentState):
    analysis_question: str = ""
    latest_input: str = ""
    current_question: str = ""
    missing_fields: list[str] = Field(default_factory=list)
    question_count: int = 0
    max_questions: int = 3
    stop_reason: str = ""


class ProfileUpdate(BaseModel):
    profile: ClientRequest
    analysis_question: str


def build_profile_chain(model):
    parser = PydanticOutputParser(pydantic_object=ProfileUpdate)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT + "\n"
         "更新完整画像和本次分析问题。画像保留本轮未涉及的字段，"
         "明确更正时更新，否认旧值但没有新值时填null，不猜测。"
         "风险偏好：保守low、稳健medium_low、中等medium、"
         "积极medium_high、激进high。本金用元，服务预算用积分，可为0。"
         "一个月按30天，一年按365天。只记录明确标的，不推测代码。"
         "分析问题保留客户要求的任务、所依据的材料或数据、相关标的及计算条件。"
         "客户更正时使用新值，保留并列任务，不自行选择服务。"
         "不附加姓名、服务积分或无关画像；没有提出任务时返回空字符串。"
         "只提取信息，不执行分析。\n{format_instructions}"),
        ("human", "最初原话：{original}\n已有画像：{profile}\n"
         "已有分析问题：{task}\n本轮追问：{question}\n客户回答：{answer}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    return prompt | model | parser


def extract_profile_node(state: ConversationState, *, profile_chain) -> dict:
    try:
        update = profile_chain.invoke({
            "original": state.user_input,
            "profile": json.dumps(state.profile, ensure_ascii=False),
            "task": state.analysis_question,
            "question": state.current_question,
            "answer": state.latest_input,
        })
        profile = update.profile.model_dump()
    except Exception as exc:
        return {
            "stop_reason": "画像提取未完成，请检查模型服务与输出格式。"
                           f"错误类型：{type(exc).__name__}",
            "path_trace": ["extract_profile"]
        }
    return {
        "profile": profile,
        "analysis_question": update.analysis_question.strip(),
        "missing_fields": [key for key in QUESTIONS if profile[key] is None],
        "path_trace": ["extract_profile"]
    }


def after_profile(state: ConversationState) -> str:
    if state.stop_reason:
        return "finish"
    if not state.missing_fields:
        return "ready"
    if state.question_count >= state.max_questions:
        return "finish"
    return "ask"


def collect_profile_reply(state: ConversationState, ask) -> dict:
    question = "\n".join(QUESTIONS[key] for key in state.missing_fields)
    update = {
        "current_question": question,
        "question_count": state.question_count + 1,
        "path_trace": ["ask_profile"]
    }
    try:
        answer = ask(question).strip()
    except (EOFError, KeyboardInterrupt):
        return {**update, "stop_reason": "输入已中止，未进入分析。"}
    update["latest_input"] = answer
    if answer in {"结束", "退出"}:
        return {**update, "stop_reason": "客户结束画像补充，未进入分析。"}
    if not answer:
        return {**update, "stop_reason": "未收到补充内容，未进入分析。"}
    return update


def ask_profile_node(state: ConversationState) -> dict:
    return collect_profile_reply(
        state, lambda question: input(f"顾问：\n{question}\n客户（可输入结束）：")
    )


def after_ask(state: ConversationState) -> str:
    return "finish" if state.stop_reason else "extract"


def normalize_v6_node(state: ConversationState) -> dict:
    update = normalize_node(state)
    update["ctx"]["query"] = state.analysis_question or "客户尚未说明分析任务"
    return update


def confirm_service_plan(state: ConversationState, ask) -> dict:
    plan = state.ctx["plan"]
    update = {"path_trace": ["confirm_plan"]}
    if plan.route == "clarify":
        return update

    budget = state.ctx["service_budget"]
    approved = False
    if plan.total_fee > budget:
        message = "积分预算不足，未执行分析。请调整预算后重新发起请求。"
    else:
        try:
            choice = ask({
                "plan": plan.model_dump(),
                "service_budget": budget,
                "question": "是否执行当前方案？请输入同意或取消。",
            }).strip()
        except (EOFError, KeyboardInterrupt):
            choice = ""
        approved = choice == "同意"
        message = "本次方案未获同意，未执行分析。"

    plan = plan.model_copy()
    plan.confirmed_service_plan = "approved" if approved else "rejected"
    update["ctx"] = {**state.ctx, "plan": plan}
    if not approved:
        update["result"] = {"report": message}
    return update


def confirm_plan_node(state: ConversationState) -> dict:
    plan = state.ctx["plan"]
    if plan.route != "clarify":
        print("服务方案：", plan.name, "所需积分：", plan.total_fee)
        print("本次预算：", state.ctx["service_budget"])
    return confirm_service_plan(state, lambda prompt: input(prompt["question"]))


def after_confirm(state: ConversationState) -> str:
    plan = state.ctx["plan"]
    if plan.route == "clarify" or plan.confirmed_service_plan == "approved":
        return plan.route
    return END


def fundamental_node(state: ConversationState, *, fundamental_chain) -> dict:
    result = fundamental_chain.invoke(state.ctx)
    return {"result": result, "path_trace": ["fundamental"]}


def quantitative_node(state: ConversationState, *, quantitative_chain) -> dict:
    result = {"report": quantitative_chain.invoke(state.ctx)}
    return {"result": result, "path_trace": ["quantitative"]}


def clarify_node(state: ConversationState, *, clarify_chain) -> dict:
    result = {"report": clarify_chain.invoke(state.ctx)}
    return {"result": result, "path_trace": ["clarify"]}


def stop_profile_node(state: ConversationState) -> dict:
    reason = state.stop_reason or "已达到追问上限，画像仍不完整，未进入分析。"
    if state.missing_fields:
        reason += "\n尚需补充：" + "；".join(QUESTIONS[k] for k in state.missing_fields)
    return {"result": {"report": reason}, "path_trace": ["stop_profile"]}


def build_profile_graph(model, ask):
    """注册画像补全流程，返回可继续添加服务节点的图。"""
    profile_chain = build_profile_chain(model)
    builder = StateGraph(ConversationState)
    builder.add_node(
        "extract_profile", partial(extract_profile_node, profile_chain=profile_chain)
    )
    builder.add_node("ask_profile", ask)
    builder.add_node("normalize", normalize_v6_node)
    builder.add_node("stop_profile", stop_profile_node)
    builder.add_edge(START, "extract_profile")
    builder.add_conditional_edges(
        "extract_profile",
        after_profile,
        {"ready": "normalize", "ask": "ask_profile", "finish": "stop_profile"},
    )
    builder.add_conditional_edges(
        "ask_profile", after_ask, {"extract": "extract_profile", "finish": "stop_profile"}
    )
    builder.add_edge("stop_profile", END)
    return builder


def service_graph_builder(model, chat_v3, fundamental_chain, *,
                          ask=ask_profile_node, confirm=confirm_plan_node):
    """按第八章的节点和边建图，允许替换接收客户回复的两个节点。"""
    conversation_builder = build_profile_graph(model, ask)
    quantitative_chain, clarify_chain = build_analysis_chains(chat_v3)
    conversation_builder.add_node("router", build_router_node(model))
    conversation_builder.add_node("service_plan", service_plan_node)
    conversation_builder.add_node("confirm_plan", confirm)
    conversation_builder.add_node(
        "fundamental",
        partial(fundamental_node, fundamental_chain=fundamental_chain),
    )
    conversation_builder.add_node(
        "quantitative",
        partial(quantitative_node, quantitative_chain=quantitative_chain),
    )
    conversation_builder.add_node(
        "clarify", partial(clarify_node, clarify_chain=clarify_chain)
    )

    conversation_builder.add_edge("normalize", "router")
    conversation_builder.add_edge("router", "service_plan")
    conversation_builder.add_edge("service_plan", "confirm_plan")
    conversation_builder.add_conditional_edges(
        "confirm_plan",
        after_confirm,
        ["fundamental", "quantitative", "clarify", END],
    )
    for name in ["fundamental", "quantitative", "clarify"]:
        conversation_builder.add_edge(name, END)
    return conversation_builder
