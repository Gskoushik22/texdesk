"""LLM providers behind one small interface, so the agent can run on Gemini
(free tier), or on a scripted fake model in tests."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str = ""


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Provider-native message (e.g. Gemini Content). Sent back unchanged on the next
    # turn, because newer Gemini models attach thought signatures to tool calls.
    raw: Any = None


# Conversation turns the agent keeps:
#   {"role": "user", "content": str}
#   {"role": "assistant", "content": str, "tool_calls": [ToolCall], "raw": Any}
#   {"role": "tool", "name": str, "content": dict, "id": str}


class LLMProvider(Protocol):
    def chat(self, system: str, turns: list[dict], tools: list[dict]) -> LLMReply: ...


log = logging.getLogger("texdesk.llm")
RETRYABLE = {429, 500, 503}


class GeminiProvider:
    """Gemini with retries on overload (429/5xx) and optional fallback models.

    TEXDESK_MODEL           primary model
    TEXDESK_FALLBACK_MODELS comma-separated models to try if the primary stays overloaded
    """

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 client: Any = None, retries: int = 3, backoff: float = 2.0):
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])
        self.client = client
        self.model = model or os.getenv("TEXDESK_MODEL", "gemini-3.5-flash-lite")
        self.fallbacks = [m.strip() for m in os.getenv("TEXDESK_FALLBACK_MODELS", "").split(",") if m.strip()]
        self.retries = retries
        self.backoff = backoff

    def _generate(self, contents, config):
        last_err: Optional[Exception] = None
        for model in [self.model, *self.fallbacks]:
            for attempt in range(self.retries):
                try:
                    return self.client.models.generate_content(model=model, contents=contents, config=config)
                except Exception as e:
                    code = getattr(e, "code", None) or getattr(e, "status_code", None)
                    if code not in RETRYABLE:
                        raise
                    last_err = e
                    wait = self.backoff * (2 ** attempt)
                    log.warning("%s busy (%s), retry %d/%d in %.0fs", model, code, attempt + 1, self.retries, wait)
                    time.sleep(wait)
        raise RuntimeError(
            "Gemini is overloaded right now (tried "
            + ", ".join([self.model, *self.fallbacks])
            + "). Wait a minute and try again, or set TEXDESK_FALLBACK_MODELS."
        ) from last_err

    def chat(self, system: str, turns: list[dict], tools: list[dict]) -> LLMReply:
        from google.genai import types

        contents = build_gemini_contents(turns, types)

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.1,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=s["name"], description=s["description"],
                                          parameters_json_schema=s["parameters"]) for s in tools])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self._generate(contents, config)
        content = resp.candidates[0].content
        reply = LLMReply(raw=content)
        for part in (content.parts or []):
            if part.function_call:
                reply.tool_calls.append(ToolCall(part.function_call.name, dict(part.function_call.args or {})))
            elif part.text:
                reply.text += part.text
        return reply


def build_gemini_contents(turns: list[dict], types) -> list:
    """Convert agent turns to Gemini Contents. Consecutive tool results are grouped
    into one user turn, and model turns are replayed verbatim when available."""
    contents: list = []
    for t in turns:
        if t["role"] == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=t["content"])]))
        elif t["role"] == "assistant":
            if t.get("raw") is not None:
                contents.append(t["raw"])
                continue
            parts = [types.Part(text=t["content"])] if t.get("content") else []
            parts += [types.Part(function_call=types.FunctionCall(name=c.name, args=c.args))
                      for c in t.get("tool_calls", [])]
            contents.append(types.Content(role="model", parts=parts))
        elif t["role"] == "tool":
            part = types.Part(function_response=types.FunctionResponse(name=t["name"], response=t["content"]))
            prev = contents[-1] if contents else None
            if prev is not None and prev.role == "user" and prev.parts and prev.parts[0].function_response:
                prev.parts.append(part)
            else:
                contents.append(types.Content(role="user", parts=[part]))
    return contents


class ScriptedProvider:
    """Replays a fixed list of replies. Used in tests and offline demos."""

    def __init__(self, replies: list[LLMReply]):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def chat(self, system: str, turns: list[dict], tools: list[dict]) -> LLMReply:
        self.seen.append(list(turns))
        if not self.replies:
            return LLMReply(text="(no more scripted replies)")
        return self.replies.pop(0)


def default_provider() -> LLMProvider:
    if os.getenv("GEMINI_API_KEY"):
        return GeminiProvider()
    raise RuntimeError("Set GEMINI_API_KEY (free at https://aistudio.google.com/apikey).")
