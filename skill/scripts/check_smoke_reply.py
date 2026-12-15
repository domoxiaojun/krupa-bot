"""Check that a non-streaming model/RAG probe returned a valid answer, embedding, or rerank score."""

import json
import math
import re
import sys
from pathlib import Path
from typing import TypeAlias, cast

Json: TypeAlias = 'None | bool | int | float | str | list[Json] | dict[str, Json]'
_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)


def _is_real_number(val: Json) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _strip_think_blocks(text: str) -> str:
    cleaned = _THINK_CLOSED_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def has_answer(protocol: str, payload: Json) -> bool:
    if not isinstance(payload, dict) or payload.get("error") is not None:
        return False
    if protocol == "embeddings":
        data = payload.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            return False
        emb = data[0].get("embedding")
        if not isinstance(emb, list) or not emb:
            return False
        return all(_is_real_number(v) for v in emb) and any(abs(float(cast(float, v))) > 0.0 for v in emb)
    if protocol == "rerank":
        raw_items = payload.get("results")
        if not isinstance(raw_items, list):
            raw_items = payload.get("data")
        if not isinstance(raw_items, list) or len(raw_items) < 2:
            return False
        scores: dict[int, float] = {}
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            idx = item.get("index")
            score = item.get("relevance_score")
            if isinstance(idx, int) and not isinstance(idx, bool) and _is_real_number(score):
                scores[idx] = float(cast(float, score))
        return (
            0 in scores
            and 1 in scores
            and _is_real_number(scores[0])
            and _is_real_number(scores[1])
            and scores[0] > 1e-3
            and (scores[0] - scores[1]) > 1e-3
        )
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
            return bool(_strip_think_blocks(content))
        return isinstance(content, list) and any(
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(text := block.get("text"), str)
            and bool(_strip_think_blocks(text))
            for block in content
        )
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
    if len(sys.argv) < 3:
        sys.exit("ERROR: 用法: check_smoke_reply.py <openai|anthropic|embeddings|rerank> <response.json>")
    protocol, filename = sys.argv[1], sys.argv[2]
    try:
        data = cast(Json, json.loads(Path(filename).read_text(encoding="utf-8")))
        valid = has_answer(protocol, data)
    except (OSError, ValueError):
        valid = False
    if not valid:
        if protocol == "embeddings":
            sys.exit("ERROR: embeddings 返回 HTTP 200，但响应中没有有效非零向量")
        if protocol == "rerank":
            sys.exit("ERROR: rerank 返回 HTTP 200，但相关性分数异常或排序结果无效")
        sys.exit(f"ERROR: {protocol} 对话返回 HTTP 200，但响应中没有有效回答正文")
