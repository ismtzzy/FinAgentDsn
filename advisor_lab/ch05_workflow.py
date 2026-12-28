import math


def normalize_request(data: dict) -> dict:
    query = data["user_input"].strip()
    if not query:
        raise ValueError("请提供本次分析请求")

    profile = data["profile"]
    budget = profile["service_budget"]
    if (
        not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget < 0
    ):
        raise ValueError("请先明确非负、有限的服务积分预算")

    return {
        "query": query,
        "name": profile["name"],
        "risk_preference": profile["risk_preference"],
        "service_budget": budget,
        "thread_id": data["thread_id"]
    }


from typing import Literal
from pydantic import BaseModel, Field

class RouteResult(BaseModel):
    route: Literal["fundamental", "quantitative", "clarify"]
    reason: str = Field(description="用一句话说明分类依据")


SERVICE_MENU = {
    "fundamental": {"name": "基本面分析思路", "fee": 10},
    "quantitative": {"name": "量化分析与计算", "fee": 30},
    "clarify": {"name": "需求澄清", "fee": 0}
}

class ServicePlan(BaseModel):
    route: str
    name: str
    total_fee: int
    confirmed_service_plan: Literal[
        "pending", "approved", "rejected"
    ] = "pending"

def build_service_plan(ctx: dict, *, service_menu=SERVICE_MENU) -> ServicePlan:
    route = ctx["classification"].route
    service = service_menu[route]
    return ServicePlan(
        route=route,
        name=service["name"],
        total_fee=service["fee"]
    )


def build_router_chain(model):
    from langchain_core.prompts import ChatPromptTemplate

    router_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """只对客户本次请求分类，不执行分析。
fundamental：解读财报、估值、行业或公告事件，
以及依据文档材料解释相关问题。
quantitative：解释组合收益、风险与配置方法，
或利用行情计算组合指标、优化权重。
clarify：需求不明确、超出上述范围，
或明确同时要求两类服务，需要先选择本次任务。

分类规则：
1. 依据材料总结或解释风险，归为fundamental。
2. 利用行情计算风险指标或组合权重，归为quantitative。
3. 不要只看到“风险”就选择quantitative。
4. 量化任务明确但计算参数不完整，仍归为quantitative。
5. 客户风险偏好仅作为背景，不能代替本次任务。
返回类别，并用一句话说明理由。"""
        ),
        (
            "human",
            "客户：{name}\n"
        "风险偏好：{risk_preference}\n"
        "本次请求：{query}"
        )
    ])

    return router_prompt | model.with_structured_output(
        RouteResult, method="function_calling"
    )


def build_analysis_chains(chat_v3):
    """构建各章共用的量化分析链和需求澄清链。"""
    from langchain_core.runnables import RunnableLambda

    def run_quantitative(ctx: dict) -> str:
        return chat_v3(ctx["thread_id"], ctx["query"])

    quantitative_chain = RunnableLambda(run_quantitative)

    clarify_chain = RunnableLambda(
        lambda ctx: (
            "本次可选择基本面解读或量化分析。"
            "请说明希望处理的对象和问题；"
            "若两类都需要，请先选择本次优先处理的一类。"
        )
    )

    return quantitative_chain, clarify_chain


def build_plan_executor(
    fundamental_chain, quantitative_chain, clarify_chain, *, reject_processed=False,
):
    """组装按既有方案执行分析的入口。"""
    from langchain_core.runnables import RunnableBranch

    branch = RunnableBranch(
        (
            lambda ctx: ctx["plan"].route == "fundamental",
            fundamental_chain
        ),
        (
            lambda ctx: ctx["plan"].route == "quantitative",
            quantitative_chain
        ),
        clarify_chain
    )

    def execute(ctx: dict, approved: bool = False) -> dict:
        plan = ctx["plan"]
        if reject_processed and plan.confirmed_service_plan != "pending": #reject_processed 是一个防重复执行开关
            raise ValueError("该方案已处理，请勿重复执行")

        if plan.route == "clarify":
            return {"report": branch.invoke(ctx)}

        if plan.total_fee > ctx["service_budget"]:
            plan.confirmed_service_plan = "rejected"
            return {"report": "积分预算不足，本次未执行分析。"}

        if not approved:
            plan.confirmed_service_plan = "rejected"
            return {"report": "本次方案未获同意，未执行分析。"}

        result = branch.invoke(ctx)
        plan.confirmed_service_plan = "approved"
        return result if isinstance(result, dict) else {"report": result}

    return execute


def build_v4(
    fundamental_chain, router_chain, quantitative_chain, clarify_chain, *,
    plan_builder=build_service_plan, default_thread_id="linyi_v4",
    reject_processed=False,
):
    """用传入的分析组件组装方案生成和执行入口。"""
    from langchain_core.runnables import RunnableLambda, RunnablePassthrough

    classify = RunnableLambda(normalize_request) | RunnablePassthrough.assign(
        classification=router_chain
    )

    execute = build_plan_executor(
        fundamental_chain, quantitative_chain, clarify_chain,
        reject_processed=reject_processed,
    )

    def invest_advisor(
        user_input: str,
        profile: dict,
        thread_id: str = default_thread_id
    ) -> dict:
        request = {
            "user_input": user_input,
            "profile": profile,
            "thread_id": thread_id
        }
        ctx = classify.invoke(request)
        ctx["plan"] = plan_builder(ctx)
        return ctx

    return invest_advisor, execute
