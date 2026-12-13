"""Normalize an outgoing chat so strict chat templates accept it.

Some local servers (LM Studio serving a Mistral model, for one) apply the model's own Jinja
template, and several of those refuse a conversation whose roles do not strictly alternate::

    After the optional system message, conversation roles must alternate user and
    assistant roles except for tool calls and results.

JAZ's agent loop legitimately sends two `user` messages in a row on its first turn (the task
message, then the `<return_type>` block), so :func:`normalize_chat_messages` merges runs of
same-role messages before the request leaves :class:`~jaz.llm.LiteLLM`. Merging preserves the
text and its order, so a model that accepts either form sees the same content.

Only *plain* messages are merged: `tool` messages and `assistant` messages that carry
`tool_calls` / `function_call` are left exactly as they are, so tool calling still works.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_JOIN = "\n\n"
_SYSTEM_ROLES = ("system", "developer")
#: Keys that make a message something other than plain text of its role.
_STRUCTURAL = ("tool_calls", "function_call", "tool_call_id")


def _is_plain(message: Any, roles: tuple[str, ...]) -> bool:
    if not isinstance(message, Mapping) or message.get("role") not in roles:
        return False
    if any(message.get(k) for k in _STRUCTURAL):
        return False
    content = message.get("content")
    return content is None or isinstance(content, str | list)


def _blocks(content: Any) -> list[Any]:
    """``content`` as a list of parts (a string becomes one text part; ``None`` nothing)."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return list(content)


def _merge_content(first: Any, second: Any) -> Any:
    if isinstance(first, str | None) and isinstance(second, str | None):
        parts = [c for c in (first, second) if c]
        return _JOIN.join(parts)
    blocks = _blocks(first)
    if blocks and _blocks(second):
        blocks.append({"type": "text", "text": _JOIN})
    return [*blocks, *_blocks(second)]


def _merge(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    merged = {**second, **first}  # first message's other fields (name, ...) win
    merged["content"] = _merge_content(first.get("content"), second.get("content"))
    return merged


def normalize_chat_messages(messages: list[Any]) -> list[Any]:
    """``messages`` with same-role runs merged; the caller's list and dicts are not mutated.

    - Every ``system`` (and ``developer``) message is folded into one leading message of that
      role, in order, joined with a blank line. ``developer`` is only merged with ``developer``.
    - Consecutive plain ``user`` messages are merged, as are consecutive plain ``assistant``
      messages.
    - ``tool`` messages, and ``assistant`` messages with ``tool_calls``/``function_call``, are
      passed through untouched and break a run.
    - Anything that is not a mapping is passed through untouched.
    """
    leading: dict[str, dict[str, Any]] = {}
    for m in messages:
        for role in _SYSTEM_ROLES:
            if _is_plain(m, (role,)):
                if role in leading:
                    leading[role] = _merge(leading[role], m)
                else:
                    leading[role] = dict(m)
    out: list[Any] = [leading[r] for r in _SYSTEM_ROLES if r in leading]
    for m in messages:
        if any(_is_plain(m, (role,)) for role in _SYSTEM_ROLES):
            continue
        if (
            out
            and _is_plain(m, ("user", "assistant"))
            and _is_plain(out[-1], (m["role"],))
        ):
            out[-1] = _merge(out[-1], m)
        else:
            out.append(m)
    return out
