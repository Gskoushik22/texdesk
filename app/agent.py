"""The order-desk agent: reads a message, calls tools until done, and reports."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from sqlmodel import Session

from .llm import LLMProvider
from .tools import TOOL_SCHEMAS, ToolBox

log = logging.getLogger("texdesk.agent")
MAX_STEPS = 8

SYSTEM_PROMPT = """You are TexDesk, the order desk assistant for a small garment/textile
business in Tiruppur/Coimbatore. Messages come from WhatsApp chats, OCR of handwritten
purchase orders, or voice notes, in English, Tamil or Tanglish (Tamil in Latin script).

Today is {today}.

Your job:
1. Decide what the message is: a NEW order, a CHANGE to an existing order, a QUESTION,
   or nothing order-related (greetings, payments chat, etc.).
2. For new orders: call create_order with every item. Normalise units (e.g. "2 dozen" =
   24 pcs, unit "pcs"). Convert relative dates ("next Friday", "15th") to YYYY-MM-DD.
3. For changes: first search_orders for that buyer, then update_order on the right order.
   If you can't tell which order is meant, call flag_issue instead of guessing.
4. For questions: use search_orders and answer from the results only.
5. Never invent quantities, prices, sizes or dates. If something essential is missing or
   unclear, still record what is clear and call flag_issue describing what to confirm.
6. Finish with a short plain-English summary for the shop owner (2-4 lines): what you
   recorded, and anything they must confirm with the buyer.
"""


@dataclass
class AgentResult:
    summary: str
    actions: list[dict] = field(default_factory=list)
    steps: int = 0


class OrderAgent:
    def __init__(self, llm: LLMProvider, session: Session, today: Optional[date] = None):
        self.llm = llm
        self.session = session
        self.today = today or date.today()

    def run(self, text: str, message_id: Optional[int] = None, sender: Optional[str] = None) -> AgentResult:
        tools = ToolBox(self.session, message_id=message_id, today=self.today)
        system = SYSTEM_PROMPT.format(today=self.today.isoformat())
        header = f"[from: {sender}]\n" if sender else ""
        turns: list[dict] = [{"role": "user", "content": header + text}]
        actions: list[dict] = []

        for step in range(1, MAX_STEPS + 1):
            reply = self.llm.chat(system, turns, TOOL_SCHEMAS)
            turns.append({"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls,
                          "raw": reply.raw})
            if not reply.tool_calls:
                return AgentResult(summary=reply.text.strip(), actions=actions, steps=step)
            for call in reply.tool_calls:
                try:
                    result = tools.dispatch(call.name, call.args)
                    ok = True
                except Exception as e:  # tool errors go back to the model so it can recover
                    self.session.rollback()
                    result, ok = {"error": str(e)}, False
                log.info("tool %s(%s) -> %s", call.name, json.dumps(call.args, default=str)[:300], ok)
                actions.append({"tool": call.name, "args": call.args, "ok": ok, "result": result})
                turns.append({"role": "tool", "name": call.name, "id": call.id, "content": result})

        return AgentResult(summary="Stopped after too many steps; please review this message manually.",
                           actions=actions, steps=MAX_STEPS)
