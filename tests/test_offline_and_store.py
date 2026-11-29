import json

import pytest

from support_agent import Session


def chat(agent, *lines):
    s = Session()
    return s, [agent.respond(s, line) for line in lines]


def test_faq_answers_from_knowledge_base(offline_agent):
    _, (r1, r2, r3) = chat(
        offline_agent,
        "What are the delivery costs?",
        "How long do refunds take?",
        "Can I pay with PayPal?",
    )
    assert "£3.95" in r1.text and r1.tool_calls[0].name == "search_knowledge_base"
    assert "5 working days" in r2.text
    assert "PayPal" in r3.text


def test_unknown_question_does_not_invent(offline_agent):
    _, (r,) = chat(offline_agent, "How do I fly to the moon?")
    assert "couldn't find" in r.text


def test_order_lookup_needs_both_id_and_email(offline_agent):
    _, (r1, r2) = chat(offline_agent, "Where is my order ORD-1001?", "sam@example.com")
    assert "email" in r1.text.lower() and not r1.tool_calls
    assert "RM123456789GB" in r2.text and r2.tool_calls[0].name == "lookup_order"


def test_order_wrong_email_reveals_nothing(offline_agent):
    _, (r,) = chat(offline_agent, "track ORD-1001 for eve@example.com")
    assert "No order matches" in r.text and "Royal Mail" not in r.text


def test_latest_order_details_win(offline_agent):
    _, (_, r) = chat(
        offline_agent, "ORD-1001 sam@example.com where is it", "and ORD-1002 alex@example.com?"
    )
    assert "ORD-1002" in r.text and "processing" in r.text


def test_policy_question_mentioning_order_goes_to_faq(offline_agent):
    _, (r,) = chat(offline_agent, "What is your order cancellation policy?")
    assert "dispatched" in r.text and r.tool_calls[0].name == "search_knowledge_base"


def test_ticket_flow_uses_fresh_email(offline_agent, backend):
    _, (_, r1, r2) = chat(
        offline_agent,
        "ORD-1001 sam@example.com status?",
        "My jacket arrived damaged",
        "jo@example.com",
    )
    assert "email" in r1.text and not r1.tool_calls  # did not reuse sam@
    assert "ticket T-" in r2.text
    ticket = json.loads(backend.tickets_path.read_text().splitlines()[-1])
    assert ticket["email"] == "jo@example.com" and "damaged" in ticket["summary"]


def test_escalation_hands_off(offline_agent):
    s, (r1, r2) = chat(offline_agent, "I want to speak to a human", "hello?")
    assert r1.escalated and s.escalated and r2.escalated and not r2.tool_calls


def test_greeting_and_thanks(offline_agent):
    _, (r1, r2) = chat(offline_agent, "hi", "thanks!")
    assert "help" in r1.text and "welcome" in r2.text


def test_store_tools_direct(backend):
    assert (
        backend.lookup_order("#ord-1002", " ALEX@example.com ")["order"]["status"] == "processing"
    )
    assert "email" not in backend.lookup_order("ORD-1002", "alex@example.com")["order"]
    assert not backend.search_knowledge_base("quantum gluons")["found"]
    assert backend.create_ticket("x", "a@b.co", priority="urgent!!")["created"]
    assert json.loads(backend.tickets_path.read_text())["priority"] == "normal"
    assert backend.escalate_to_human("upset")["escalated"]


@pytest.mark.parametrize("text", ["", "   "])
def test_blank_messages(offline_agent, text):
    assert "more" in offline_agent.respond(Session(), text).text
