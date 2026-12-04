"""Claude chat model for the LangGraph agent, built on the official Anthropic Python SDK.

Why a thin adapter instead of a generic wrapper:
- Claude Opus 5.5 always thinks, and its thinking blocks must be sent back *unchanged* on the next
  request of a tool loop. We keep the raw response content on the AIMessage and replay it verbatim.
- Token usage is copied into `usage_metadata` so the agent's JSONL traces record real numbers.
- A `refusal` stop reason becomes a plain, tool-free reply instead of an exception.

Credentials resolve the SDK's usual way (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an
`ant auth login` profile). Nothing is logged except usage counts.
"""

from __future__ import annotations

import json
import os
from typing import Any, List, Optional, Sequence

import anthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, PrivateAttr

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
RAW_CONTENT_KEY = "anthropic_content"
REFUSAL_REPLY = "I'm sorry, I can't help with that request. Please contact support if you need a refund reviewed."


def has_claude_credentials() -> bool:
    """True when an env-var credential is present (profiles from `ant auth login` also work at runtime)."""
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def _tool_to_anthropic(tool: Any) -> dict[str, Any]:
    """Converts a LangChain tool to an Anthropic tool definition.

    InjectedState arguments (user_email/thread_id) are excluded by LangChain's schema conversion,
    so the model never sees - and cannot set - the customer identity.
    """
    fn = convert_to_openai_tool(tool)["function"]
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    return {"name": fn["name"], "description": fn.get("description", ""), "input_schema": params}


def _to_anthropic_messages(messages: Sequence[BaseMessage]) -> tuple[str, list[dict[str, Any]]]:
    """Maps LangChain messages to (system, messages) for the Messages API.

    Consecutive ToolMessages are merged into a single user turn of tool_result blocks, as the API
    expects all results for one assistant turn together.
    """
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []

    for msg in messages:
        if isinstance(msg, SystemMessage):
            system_parts.append(str(msg.content))
        elif isinstance(msg, HumanMessage):
            out.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            raw = msg.additional_kwargs.get(RAW_CONTENT_KEY)
            if raw:
                out.append({"role": "assistant", "content": raw})  # verbatim replay
            elif msg.tool_calls:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": str(msg.content)})
                for tc in msg.tool_calls:
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["args"]})
                out.append({"role": "assistant", "content": blocks})
            elif msg.content:
                # e.g. a reply produced by a guardrail node rather than the model
                out.append({"role": "assistant", "content": str(msg.content)})
        elif isinstance(msg, ToolMessage):
            block = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": str(msg.content),
            }
            if getattr(msg, "status", None) == "error":
                block["is_error"] = True
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})

    return "\n\n".join(system_parts), out


class ClaudeChatModel(BaseChatModel):
    """LangChain-compatible chat model that calls Claude through the Anthropic SDK."""

    model: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL))
    effort: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_EFFORT", "medium"))
    max_tokens: int = 16000
    use_fallbacks: bool = True
    tools: list[dict[str, Any]] = Field(default_factory=list)
    _client: Optional[anthropic.Anthropic] = PrivateAttr(default=None)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ClaudeChatModel":
        return self.model_copy(update={"tools": [_tool_to_anthropic(t) for t in tools]})

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic()
        return self._client

    @property
    def _llm_type(self) -> str:
        return "anthropic-claude"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system, api_messages = _to_anthropic_messages(messages)

        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": api_messages,
            # Thinking is always on for Opus 5.5; effort is the depth control (its default is medium).
            "output_config": {"effort": self.effort},
        }
        if system:
            params["system"] = system
        if self.tools:
            params["tools"] = self.tools
        if self.use_fallbacks:
            # Server-side fallback on a policy decline; the server picks the fallback model.
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"

        response = self.client.beta.messages.create(**params)

        usage = response.usage
        input_tokens = int(usage.input_tokens or 0) + int(getattr(usage, "cache_read_input_tokens", 0) or 0) + int(
            getattr(usage, "cache_creation_input_tokens", 0) or 0
        )
        output_tokens = int(usage.output_tokens or 0)
        usage_metadata = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
        response_metadata = {
            "model": response.model,
            "stop_reason": response.stop_reason,
            "request_id": getattr(response, "_request_id", None),
        }

        if response.stop_reason == "refusal":
            msg = AIMessage(content=REFUSAL_REPLY, usage_metadata=usage_metadata, response_metadata=response_metadata)
            return ChatResult(generations=[ChatGeneration(message=msg)])

        raw_content = [block.model_dump(mode="json", exclude_none=True) for block in response.content]
        text = "".join(b.text for b in response.content if b.type == "text")
        tool_calls = [
            {"name": b.name, "args": json.loads(json.dumps(b.input)), "id": b.id, "type": "tool_call"}
            for b in response.content
            if b.type == "tool_use"
        ]

        msg = AIMessage(
            content=text,
            tool_calls=tool_calls,
            additional_kwargs={RAW_CONTENT_KEY: raw_content},
            usage_metadata=usage_metadata,
            response_metadata=response_metadata,
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])
