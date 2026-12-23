"""TexDesk REST API."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sqlmodel import Session, select

from .agent import OrderAgent
from .db import get_session, init_db
from .llm import LLMProvider, default_provider
from .models import Flag, Message, Order, OrderStatus
from .ocr import OCRUnavailable, image_to_text
from .tools import _order_dict

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_app):
    init_db()
    yield


app = FastAPI(title="TexDesk", description="AI order desk for textile MSMEs", lifespan=lifespan)
STATIC = Path(__file__).parent / "static"
log = logging.getLogger("texdesk")


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    """Return errors as JSON so the dashboard can show what went wrong."""
    log.exception("Error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})

_provider: Optional[LLMProvider] = None


def get_llm() -> LLMProvider:
    global _provider
    if _provider is None:
        try:
            _provider = default_provider()
        except Exception as e:
            raise HTTPException(503, f"LLM not configured: {e}")
    return _provider


class MessageIn(BaseModel):
    text: str
    sender: Optional[str] = None
    channel: str = "api"


class AskIn(BaseModel):
    question: str


def _process(session: Session, llm: LLMProvider, text: str, sender, channel, media_path=None) -> dict:
    msg = Message(text=text, sender=sender, channel=channel, media_path=media_path)
    session.add(msg)
    session.commit()
    session.refresh(msg)
    result = OrderAgent(llm, session).run(text, message_id=msg.id, sender=sender)
    msg.agent_summary = result.summary
    session.add(msg)
    session.commit()
    return {"message_id": msg.id, "summary": result.summary, "actions": result.actions}


@app.post("/messages")
def ingest_message(body: MessageIn, session: Session = Depends(get_session), llm=Depends(get_llm)):
    """A WhatsApp/Telegram text, a voice-note transcript, or pasted text."""
    return _process(session, llm, body.text, body.sender, body.channel)


@app.post("/upload")
async def ingest_image(file: UploadFile = File(...), sender: Optional[str] = Form(None),
                       session: Session = Depends(get_session), llm=Depends(get_llm)):
    """A photo of a handwritten or printed purchase order."""
    data = await file.read()
    try:
        text = image_to_text(data)
    except OCRUnavailable as e:
        raise HTTPException(501, str(e))
    if not text:
        raise HTTPException(422, "Could not read any text from the image.")
    out = _process(session, llm, f"[OCR of purchase order photo]\n{text}", sender, "upload", file.filename)
    out["ocr_text"] = text
    return out


@app.post("/ask")
def ask(body: AskIn, session: Session = Depends(get_session), llm=Depends(get_llm)):
    """Owner asks: 'what's pending for Ravi Tex?', 'what ships this week?'"""
    result = OrderAgent(llm, session).run(f"[Question from shop owner] {body.question}")
    return {"answer": result.summary, "actions": result.actions}


@app.get("/orders")
def list_orders(status: Optional[OrderStatus] = None, session: Session = Depends(get_session)):
    q = select(Order).order_by(Order.delivery_date)
    if status:
        q = q.where(Order.status == status)
    return [_order_dict(o) for o in session.exec(q).all()]


@app.get("/flags")
def list_flags(include_resolved: bool = False, session: Session = Depends(get_session)):
    q = select(Flag).order_by(Flag.created_at.desc())
    if not include_resolved:
        q = q.where(Flag.resolved == False)  # noqa: E712
    return session.exec(q).all()


@app.post("/flags/{flag_id}/resolve")
def resolve_flag(flag_id: int, session: Session = Depends(get_session)):
    f = session.get(Flag, flag_id)
    if not f:
        raise HTTPException(404)
    f.resolved = True
    session.commit()
    return {"ok": True}


@app.get("/messages")
def list_messages(limit: int = 50, session: Session = Depends(get_session)):
    return session.exec(select(Message).order_by(Message.received_at.desc()).limit(limit)).all()


@app.get("/")
def dashboard():
    return FileResponse(STATIC / "index.html")
