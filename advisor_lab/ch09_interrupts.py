"""第九章：在画像追问与方案确认处暂停，并从检查点继续。"""
import sqlite3
from contextlib import closing, contextmanager

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command, interrupt

from .ch03_memory import thread_config
from .ch02_profile import QUESTIONS
from .ch05_workflow import RouteResult, ServicePlan
from .ch08_conversation import ConversationState, collect_profile_reply, confirm_service_plan


def ask_profile_node(state: ConversationState) -> dict:
    return collect_profile_reply(state, interrupt)


def confirm_plan_node(state: ConversationState) -> dict:
    return confirm_service_plan(state, interrupt)


def service_serializer(*extra_types):
    """恢复业务字典中的分类结果和服务方案对象。"""
    return JsonPlusSerializer(allowed_msgpack_modules=[RouteResult, ServicePlan, *extra_types])


@contextmanager
def sqlite_service_graph(builder, filename, *, serde=None):
    with closing(sqlite3.connect(filename, check_same_thread=False)) as conn:
        saver = SqliteSaver(conn, serde=serde or service_serializer())
        yield builder.compile(checkpointer=saver)


def show_question(value):
    if isinstance(value, str):
        print("顾问：", value)
    else:
        plan = value["plan"]
        print(f"服务方案：{plan['name']}，所需 {plan['total_fee']} 积分，"
              f"本次预算 {value['service_budget']} 积分。")
        for key, task in plan.get("tasks", {}).items():
            label = {"fundamental": "基本面子任务", "quantitative": "量化子任务"}[key]
            print(f"{label}：{task}")
        print(value["question"])


def resume_service(graph, config):
    state = graph.get_state(config)
    if state.created_at is None:
        raise ValueError("未找到任务，请核对数据库文件和任务标识。")
    while state.interrupts:
        show_question(state.interrupts[0].value)
        answer = input("客户：")
        graph.invoke(Command(resume=answer), config=config)
        state = graph.get_state(config)
    return state.values


def invest_advisor_v7(
    user_input: str, thread_id: str = "linyi_v7", *, max_questions: int = 3,
    graph,
) -> dict:
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("请用自然语言说明本次需求")
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("会话标识不能为空")
    if type(max_questions) is not int or max_questions < 0:
        raise ValueError("max_questions应为非负整数")
    initial = {
        "user_input": user_input.strip(),
        "thread_id": thread_id.strip(),
        "latest_input": user_input.strip(),
        "profile": {key: None for key in QUESTIONS},
        "question_count": 0,
        "max_questions": max_questions,
        "path_trace": [],
    }
    config = thread_config(thread_id.strip())
    if graph.get_state(config).created_at is not None:
        raise ValueError("任务标识已使用，请恢复原任务或使用新标识。")
    return graph.invoke(
        initial,
        config={
            **config,
            "recursion_limit": 20 + 3 * max_questions,
        },
    )
