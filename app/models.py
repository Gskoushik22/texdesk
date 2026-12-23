"""Database models for TexDesk."""

from datetime import date, datetime, timezone
from enum import Enum
from typing import List, Optional

from sqlmodel import Field, Relationship, SQLModel


class OrderStatus(str, Enum):
    pending = "pending"
    confirmed = "confirmed"
    in_production = "in_production"
    dispatched = "dispatched"
    cancelled = "cancelled"


class Buyer(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    phone: Optional[str] = None
    aliases: str = ""  # comma-separated other spellings, e.g. "Ravi Tex,ரவி டெக்ஸ்"

    orders: List["Order"] = Relationship(back_populates="buyer")


class Message(SQLModel, table=True):
    """Every raw input (WhatsApp text, OCR'd purchase order, voice transcript)."""

    id: Optional[int] = Field(default=None, primary_key=True)
    channel: str = "api"  # api | whatsapp | telegram | upload
    sender: Optional[str] = None
    text: str
    media_path: Optional[str] = None
    received_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    agent_summary: Optional[str] = None


class Order(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    buyer_id: int = Field(foreign_key="buyer.id")
    status: OrderStatus = OrderStatus.pending
    delivery_date: Optional[date] = None
    notes: str = ""
    source_message_id: Optional[int] = Field(default=None, foreign_key="message.id")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    buyer: Buyer = Relationship(back_populates="orders")
    items: List["OrderItem"] = Relationship(
        back_populates="order", sa_relationship_kwargs={"cascade": "all, delete-orphan"}
    )
    flags: List["Flag"] = Relationship(back_populates="order")


class OrderItem(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    order_id: int = Field(foreign_key="order.id")
    item: str  # e.g. "round-neck T-shirt"
    fabric: Optional[str] = None  # e.g. "cotton 180 GSM"
    color: Optional[str] = None
    size: Optional[str] = None
    quantity: int
    unit: str = "pcs"
    unit_price: Optional[float] = None

    order: Order = Relationship(back_populates="items")


class Flag(SQLModel, table=True):
    """Something a human should look at: conflicts, missing info, risky changes."""

    id: Optional[int] = Field(default=None, primary_key=True)
    order_id: Optional[int] = Field(default=None, foreign_key="order.id")
    message_id: Optional[int] = Field(default=None, foreign_key="message.id")
    kind: str  # missing_info | past_delivery_date | possible_duplicate | quantity_change | unknown_buyer | other
    detail: str
    resolved: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    order: Optional[Order] = Relationship(back_populates="flags")
