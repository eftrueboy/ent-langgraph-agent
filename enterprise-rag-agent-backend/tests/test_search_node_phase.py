# -*- coding: utf-8 -*-
import pytest

from services.langgraph_agent.nodes.search import _search_out
from services.langgraph_agent.state import Action
from services.langgraph_agent.conversation_phase import ConversationPhase


def test_search_out_ask_user_maps_to_waiting_slot():
    out = _search_out({"action": Action.ASK_USER.value})
    assert out["conversation_phase"] == ConversationPhase.WAITING_SLOT.value


def test_search_out_error_maps_to_error_phase():
    out = _search_out({"error": "boom"})
    assert out["conversation_phase"] == ConversationPhase.ERROR.value
