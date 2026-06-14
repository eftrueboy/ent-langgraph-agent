from services.langgraph_agent.app import LangGraphApp


def test_extract_assistant_reply_prefers_executor_answer():
    app = LangGraphApp(checkpointer=None)
    outputs = {
        "planner": {"thought": "规划中"},
        "executor": {"full_answer": "最终答案"},
        "ask_user": {"thought": "请补充信息"},
    }
    assert app._extract_assistant_reply(outputs) == "最终答案"


def test_extract_assistant_reply_falls_back_to_ask_user():
    app = LangGraphApp(checkpointer=None)
    outputs = {
        "ask_user": {"thought": "请补充姓名"},
    }
    assert app._extract_assistant_reply(outputs) == "请补充姓名"
