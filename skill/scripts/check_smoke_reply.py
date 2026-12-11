"""Check that a non-streaming model probe returned a visible answer."""

import json
import sys
from pathlib import Path
from typing import TypeAlias, cast

Json: TypeAlias = 'None | bool | int | float | str | list[Json] | dict[str, Json]'


def has_answer(protocol: str, payload: Json) -> bool:
    if not isinstance(payload, dict) or payload.get("error") is not None:
        return False
    content = payload.get("content")
    if protocol == "openai":
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return False
        message = choices[0].get("message")
        if not isinstance(message, dict):
            return False
        content = message.get("content")
        if isinstance(content, str):
            return bool(content.strip())
    elif protocol != "anthropic":
        return False
    return isinstance(content, list) and any(
        isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(text := block.get("text"), str)
        and text.strip()
        for block in content
    )


if __name__ == "__main__":
    protocol, filename = sys.argv[1:]
    try:
        data = cast(Json, json.loads(Path(filename).read_text(encoding="utf-8")))
        valid = has_answer(protocol, data)
    except (OSError, ValueError):
        valid = False
    if not valid:
        sys.exit(f"ERROR: {protocol} 对话返回 HTTP 200，但响应中没有有效回答正文")
