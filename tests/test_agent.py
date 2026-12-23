from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine, select
from sqlmodel.pool import StaticPool

from app import main
from app.agent import OrderAgent
from app.llm import LLMReply, ScriptedProvider, ToolCall
from app.models import Flag, Order
from app.tools import ToolBox

TODAY = date(2026, 12, 22)


@pytest.fixture
def session():
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(eng)
    with Session(eng) as s:
        yield s


def new_order_call(buyer="Ravi Tex", qty=500, date_="2026-12-26"):
    return ToolCall("create_order", {
        "buyer_name": buyer, "delivery_date": date_,
        "items": [{"item": "round-neck T-shirt", "color": "black", "fabric": "cotton 180 GSM", "quantity": qty}]})


def test_agent_creates_order_from_message(session):
    llm = ScriptedProvider([LLMReply(tool_calls=[new_order_call()]), LLMReply(text="Recorded 500 black T-shirts for Ravi Tex.")])
    res = OrderAgent(llm, session, today=TODAY).run("Anna 500 pcs black round neck 180gsm, friday delivery")
    assert res.summary.startswith("Recorded")
    order = session.exec(select(Order)).one()
    assert order.buyer.name == "Ravi Tex" and order.items[0].quantity == 500
    assert order.delivery_date == date(2026, 12, 26)


def test_fuzzy_buyer_match_reuses_buyer(session):
    tb = ToolBox(session, today=TODAY)
    tb.create_order("Ravi Textiles", [{"item": "polo", "quantity": 100}], "2026-12-30")
    tb.create_order("ravi textiles ", [{"item": "hoodie", "quantity": 50}], "2026-12-30")
    assert len({o.buyer_id for o in session.exec(select(Order)).all()}) == 1


def test_past_date_and_missing_date_are_flagged(session):
    tb = ToolBox(session, today=TODAY)
    tb.create_order("A Tex", [{"item": "polo", "quantity": 10}], "2026-12-01")
    tb.create_order("B Tex", [{"item": "polo", "quantity": 10}], None)
    kinds = {f.kind for f in session.exec(select(Flag)).all()}
    assert {"past_delivery_date", "missing_info"} <= kinds


def test_duplicate_order_is_flagged(session):
    tb = ToolBox(session, today=TODAY)
    tb.create_order("Ravi Tex", [{"item": "polo", "quantity": 10}], "2026-12-30")
    tb.create_order("Ravi Tex", [{"item": "Polo", "quantity": 10}], "2026-12-30")
    assert any(f.kind == "possible_duplicate" for f in session.exec(select(Flag)).all())


def test_quantity_change_is_flagged(session):
    tb = ToolBox(session, today=TODAY)
    oid = tb.create_order("Ravi Tex", [{"item": "polo", "quantity": 100}], "2026-12-30")["created"]["order_id"]
    tb.update_order(oid, item_quantities=[{"item": "polo", "quantity": 150}])
    assert session.get(Order, oid).items[0].quantity == 150
    assert any(f.kind == "quantity_change" for f in session.exec(select(Flag)).all())


def test_tool_error_is_returned_to_model(session):
    bad = ToolCall("create_order", {"buyer_name": "X", "items": [{"item": "polo", "quantity": 0}]})
    llm = ScriptedProvider([LLMReply(tool_calls=[bad]), LLMReply(text="Quantity missing; flagged.")])
    res = OrderAgent(llm, session, today=TODAY).run("X wants polos")
    assert res.actions[0]["ok"] is False and "quantity" in res.actions[0]["result"]["error"]
    # the error was shown to the model on its second call
    assert llm.seen[1][-1]["role"] == "tool"


def test_api_end_to_end(session):
    llm = ScriptedProvider([LLMReply(tool_calls=[new_order_call()]), LLMReply(text="Done.")])
    main.app.dependency_overrides[main.get_session] = lambda: session
    main.app.dependency_overrides[main.get_llm] = lambda: llm
    c = TestClient(main.app)
    r = c.post("/messages", json={"text": "500 black tees", "sender": "Ravi Tex"})
    assert r.status_code == 200 and r.json()["summary"] == "Done."
    assert c.get("/orders").json()[0]["buyer"] == "Ravi Tex"
    main.app.dependency_overrides.clear()


def test_missing_key_gives_readable_json_error(session, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(main, "_provider", None)
    main.app.dependency_overrides[main.get_session] = lambda: session
    c = TestClient(main.app)
    r = c.post("/messages", json={"text": "hi"})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]
    main.app.dependency_overrides.clear()


def test_unexpected_error_is_json(session):
    class Boom:
        def chat(self, *a):
            raise RuntimeError("model exploded")
    main.app.dependency_overrides[main.get_session] = lambda: session
    main.app.dependency_overrides[main.get_llm] = lambda: Boom()
    c = TestClient(main.app, raise_server_exceptions=False)
    r = c.post("/messages", json={"text": "hi"})
    assert r.status_code == 500 and "model exploded" in r.json()["detail"]
    main.app.dependency_overrides.clear()
