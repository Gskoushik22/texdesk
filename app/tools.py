"""Tools the agent can call. All writes go through here, so business rules
(duplicate checks, date sanity, quantity-change flags) are enforced in code,
not left to the LLM."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from rapidfuzz import fuzz, process
from sqlmodel import Session, select

from .models import Buyer, Flag, Order, OrderItem, OrderStatus

BUYER_MATCH_THRESHOLD = 85


# ---------- helpers ----------

def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date '{value}'. Use YYYY-MM-DD.")


def _order_dict(o: Order) -> dict[str, Any]:
    return {
        "order_id": o.id,
        "buyer": o.buyer.name if o.buyer else None,
        "status": o.status.value,
        "delivery_date": o.delivery_date.isoformat() if o.delivery_date else None,
        "notes": o.notes,
        "items": [
            {
                "item": i.item, "fabric": i.fabric, "color": i.color, "size": i.size,
                "quantity": i.quantity, "unit": i.unit, "unit_price": i.unit_price,
            }
            for i in o.items
        ],
        "open_flags": [f"{f.kind}: {f.detail}" for f in o.flags if not f.resolved],
    }


def _flag(session: Session, kind: str, detail: str, order_id=None, message_id=None) -> Flag:
    f = Flag(kind=kind, detail=detail, order_id=order_id, message_id=message_id)
    session.add(f)
    return f


def match_buyer(session: Session, name: str) -> tuple[Optional[Buyer], int]:
    buyers = session.exec(select(Buyer)).all()
    choices: dict[str, Buyer] = {}
    for b in buyers:
        choices[b.name.lower()] = b
        for a in filter(None, (s.strip() for s in b.aliases.split(","))):
            choices[a.lower()] = b
    if not choices:
        return None, 0
    best = process.extractOne(name.lower(), list(choices), scorer=fuzz.WRatio)
    if best is None:
        return None, 0
    return choices[best[0]], int(best[1])


# ---------- tools ----------

class ToolBox:
    def __init__(self, session: Session, message_id: Optional[int] = None, today: Optional[date] = None):
        self.session = session
        self.message_id = message_id
        self.today = today or date.today()

    # read tools
    def find_buyer(self, name: str) -> dict:
        buyer, score = match_buyer(self.session, name)
        if buyer and score >= BUYER_MATCH_THRESHOLD:
            return {"found": True, "buyer_id": buyer.id, "name": buyer.name, "match_score": score}
        return {"found": False, "closest": buyer.name if buyer else None, "match_score": score}

    def search_orders(self, buyer_name: Optional[str] = None, status: Optional[str] = None,
                      due_before: Optional[str] = None, limit: int = 20) -> dict:
        q = select(Order)
        if buyer_name:
            buyer, score = match_buyer(self.session, buyer_name)
            if not buyer or score < BUYER_MATCH_THRESHOLD:
                return {"orders": [], "note": f"No buyer matching '{buyer_name}'"}
            q = q.where(Order.buyer_id == buyer.id)
        if status:
            q = q.where(Order.status == OrderStatus(status))
        if due_before:
            q = q.where(Order.delivery_date <= _parse_date(due_before))
        q = q.order_by(Order.delivery_date).limit(limit)
        return {"orders": [_order_dict(o) for o in self.session.exec(q).all()]}

    # write tools
    def create_order(self, buyer_name: str, items: list[dict], delivery_date: Optional[str] = None,
                     notes: str = "", buyer_phone: Optional[str] = None) -> dict:
        if not items:
            raise ValueError("An order needs at least one item.")
        warnings: list[str] = []

        buyer, score = match_buyer(self.session, buyer_name)
        if not buyer or score < BUYER_MATCH_THRESHOLD:
            buyer = Buyer(name=buyer_name.strip(), phone=buyer_phone)
            self.session.add(buyer)
            self.session.flush()
            warnings.append(f"New buyer '{buyer.name}' created.")

        d = _parse_date(delivery_date)
        order = Order(buyer_id=buyer.id, delivery_date=d, notes=notes, source_message_id=self.message_id)
        self.session.add(order)
        self.session.flush()
        for it in items:
            qty = int(it.get("quantity") or 0)
            if qty <= 0:
                raise ValueError(f"Item '{it.get('item')}' has no valid quantity.")
            self.session.add(OrderItem(
                order_id=order.id, item=it["item"], fabric=it.get("fabric"), color=it.get("color"),
                size=it.get("size"), quantity=qty, unit=it.get("unit") or "pcs",
                unit_price=it.get("unit_price"),
            ))
        self.session.flush()

        # --- deterministic checks ---
        if d is None:
            _flag(self.session, "missing_info", "No delivery date given.", order.id, self.message_id)
        elif d < self.today:
            _flag(self.session, "past_delivery_date", f"Delivery date {d} is in the past.", order.id, self.message_id)
        recent = self.session.exec(
            select(Order).where(Order.buyer_id == buyer.id, Order.id != order.id,
                                Order.created_at >= datetime.now(timezone.utc) - timedelta(days=3),
                                Order.status != OrderStatus.cancelled)
        ).all()
        new_items = {i["item"].lower() for i in items}
        for r in recent:
            if new_items & {i.item.lower() for i in r.items}:
                _flag(self.session, "possible_duplicate",
                      f"Similar order #{r.id} from {buyer.name} in the last 3 days.", order.id, self.message_id)
        self.session.commit()
        self.session.refresh(order)
        return {"created": _order_dict(order), "warnings": warnings}

    def update_order(self, order_id: int, status: Optional[str] = None, delivery_date: Optional[str] = None,
                     item_quantities: Optional[list[dict]] = None, add_note: Optional[str] = None) -> dict:
        order = self.session.get(Order, order_id)
        if not order:
            raise ValueError(f"Order #{order_id} not found.")
        if status:
            order.status = OrderStatus(status)
        if delivery_date:
            old = order.delivery_date
            order.delivery_date = _parse_date(delivery_date)
            if old and order.delivery_date != old:
                _flag(self.session, "date_change", f"Delivery moved {old} -> {order.delivery_date}.", order.id, self.message_id)
        for change in item_quantities or []:
            match = next((i for i in order.items if i.item.lower() == change["item"].lower()), None)
            if not match:
                raise ValueError(f"Item '{change['item']}' not on order #{order_id}.")
            old_q, new_q = match.quantity, int(change["quantity"])
            if old_q != new_q:
                match.quantity = new_q
                _flag(self.session, "quantity_change", f"{match.item}: {old_q} -> {new_q}.", order.id, self.message_id)
        if add_note:
            order.notes = (order.notes + "\n" + add_note).strip()
        order.updated_at = datetime.now(timezone.utc)
        self.session.commit()
        self.session.refresh(order)
        return {"updated": _order_dict(order)}

    def flag_issue(self, kind: str, detail: str, order_id: Optional[int] = None) -> dict:
        f = _flag(self.session, kind, detail, order_id, self.message_id)
        self.session.commit()
        return {"flag_id": f.id}

    def dispatch(self, name: str, args: dict) -> Any:
        fn = TOOL_FUNCS.get(name)
        if not fn:
            raise ValueError(f"Unknown tool {name}")
        return fn(self, **args)


TOOL_FUNCS = {
    "find_buyer": ToolBox.find_buyer,
    "search_orders": ToolBox.search_orders,
    "create_order": ToolBox.create_order,
    "update_order": ToolBox.update_order,
    "flag_issue": ToolBox.flag_issue,
}

_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "item": {"type": "string", "description": "Garment or product, e.g. 'round-neck T-shirt'"},
        "fabric": {"type": "string"}, "color": {"type": "string"}, "size": {"type": "string"},
        "quantity": {"type": "integer"}, "unit": {"type": "string", "description": "pcs, kg, metres, dozen"},
        "unit_price": {"type": "number"},
    },
    "required": ["item", "quantity"],
}

TOOL_SCHEMAS = [
    {"name": "find_buyer", "description": "Look up a buyer by (possibly misspelt or Tamil) name.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "search_orders", "description": "Find existing orders. Use before updating, and to answer questions.",
     "parameters": {"type": "object", "properties": {
         "buyer_name": {"type": "string"},
         "status": {"type": "string", "enum": [s.value for s in OrderStatus]},
         "due_before": {"type": "string", "description": "YYYY-MM-DD"}}}},
    {"name": "create_order", "description": "Record a NEW order. Only when the message clearly places an order.",
     "parameters": {"type": "object", "properties": {
         "buyer_name": {"type": "string"}, "buyer_phone": {"type": "string"},
         "items": {"type": "array", "items": _ITEM_SCHEMA},
         "delivery_date": {"type": "string", "description": "YYYY-MM-DD; resolve relative dates against today"},
         "notes": {"type": "string"}},
         "required": ["buyer_name", "items"]}},
    {"name": "update_order", "description": "Change an existing order (status, date, quantities, notes).",
     "parameters": {"type": "object", "properties": {
         "order_id": {"type": "integer"},
         "status": {"type": "string", "enum": [s.value for s in OrderStatus]},
         "delivery_date": {"type": "string"},
         "item_quantities": {"type": "array", "items": {"type": "object", "properties": {
             "item": {"type": "string"}, "quantity": {"type": "integer"}}, "required": ["item", "quantity"]}},
         "add_note": {"type": "string"}},
         "required": ["order_id"]}},
    {"name": "flag_issue", "description": "Ask a human to check something ambiguous or missing.",
     "parameters": {"type": "object", "properties": {
         "kind": {"type": "string"}, "detail": {"type": "string"}, "order_id": {"type": "integer"}},
         "required": ["kind", "detail"]}},
]
