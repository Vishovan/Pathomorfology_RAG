"""Оркестратор LLM для Agent Harness: бесплатные облачные и локальные провайдеры с поддержкой tool calling."""
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..agent.llm import (
    CLOUD_PROVIDERS,
    FREE_CLOUD_URL,
    _local_endpoint,
    _pick_local_model,
    get_secret_or_env,
)

log = logging.getLogger("pathrag.harness.llm")

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_LARGE_MODEL_MARKERS = ("32b", "33b", "70b", "t-pro")


@dataclass(frozen=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    provider_label: str = ""
    error: str | None = None


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw}
    return {}


def _extract_json_tool_call(text: str) -> ToolCallRequest | None:
    """Резервный парсер JSON-вызова инструмента (поддерживает 'tool' и Ollama-формат 'name'+'arguments')."""
    cleaned = _strip_think(text)
    candidates: list[str] = [m.group(1) for m in _JSON_BLOCK_RE.finditer(cleaned)]
    stripped = cleaned.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get("tool"), str) and obj["tool"].strip():
            raw_args = obj.get("arguments")
            if raw_args is None:
                raw_args = obj.get("parameters", {})
            return ToolCallRequest(
                id="call_json_1",
                name=obj["tool"].strip(),
                arguments=_parse_args(raw_args),
            )
        if isinstance(obj.get("name"), str) and obj["name"].strip() and ("arguments" in obj or "parameters" in obj):
            raw_args = obj.get("arguments") if "arguments" in obj else obj.get("parameters")
            return ToolCallRequest(
                id="call_json_1",
                name=obj["name"].strip(),
                arguments=_parse_args(raw_args),
            )
    return None


def _resolve_target(
    provider: str,
    api_key: str | None,
    endpoint_url: str | None,
    model_name: str | None,
) -> tuple[str, dict[str, str], str, float, str]:
    """Возвращает (url, headers, model, timeout, label) для выбранного провайдера."""
    if provider in CLOUD_PROVIDERS:
        cfg = CLOUD_PROVIDERS[provider]
        key = api_key or get_secret_or_env(cfg.key_env)
        if not key:
            raise ValueError(f"Не указан API-ключ для {cfg.label} ({cfg.key_env}).")
        model = model_name or cfg.default_model
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}", **cfg.extra_headers}
        return cfg.url, headers, model, cfg.timeout, f"{cfg.label} ({model})"

    if provider in ("tbank_local", "ollama", "openai_compat"):
        ep = _local_endpoint(endpoint_url).rstrip("/")
        if not ep.endswith("/v1") and ("11434" in ep or "8000" in ep):
            ep += "/v1"
        model = _pick_local_model(ep, model_name)
        is_large = any(m in model.lower() for m in _LARGE_MODEL_MARKERS)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return f"{ep}/chat/completions", headers, model, 240.0 if is_large else 120.0, f"Ollama ({model})"

    raise ValueError(f"Неподдерживаемый провайдер оркестрации: {provider}")


def _call_free_cloud_json(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> LLMResponse:
    """Zero-config облачный провайдер (Pollinations) через JSON-протокол без API-ключей."""
    tool_lines = [
        f"- {t['function']['name']}: {t['function']['description']} | schema={json.dumps(t['function']['parameters'], ensure_ascii=False)}"
        for t in tools
    ]
    instruction = (
        "Если нужен инструмент, ответь СТРОГО одним JSON-блоком вида:\n"
        '```json\n{"tool": "<имя_инструмента>", "arguments": { ... }}\n```\n'
        "Если инструментов больше не нужно, дай обычный текстовый ответ на русском языке.\n"
        "Доступные инструменты:\n" + "\n".join(tool_lines)
    )
    flat_messages: list[dict[str, str]] = []
    for idx, msg in enumerate(messages):
        role = msg.get("role", "user")
        content = msg.get("content") or ""
        if role == "tool":
            role = "user"
            content = f"[Результат инструмента {msg.get('name', '')}]: {content}"
        if idx == 0 and role == "system":
            content = content + "\n\n" + instruction
        flat_messages.append({"role": role, "content": str(content)})

    payload = {"messages": flat_messages, "model": "openai-fast", "temperature": 0.1}
    try:
        with httpx.Client(timeout=45.0) as client:
            res = client.post(FREE_CLOUD_URL, json=payload, headers={"Content-Type": "application/json"})
    except Exception as exc:
        return LLMResponse(error=f"Ошибка сети Free Cloud: {exc}", provider_label="Free Cloud AI")

    if res.status_code != 200:
        return LLMResponse(error=f"Free Cloud вернул HTTP {res.status_code}", provider_label="Free Cloud AI")

    text = res.text.strip()
    if not text or text.startswith("<!DOCTYPE"):
        return LLMResponse(error="Free Cloud временно перегружен. Попробуйте Groq, Gemini или Ollama.", provider_label="Free Cloud AI")

    tc = _extract_json_tool_call(text)
    if tc is not None:
        return LLMResponse(tool_calls=[tc], provider_label="Free Cloud AI (JSON-orchestrator)")
    return LLMResponse(content=text, provider_label="Free Cloud AI")


def chat_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    provider: str = "groq",
    api_key: str | None = None,
    endpoint_url: str | None = None,
    model_name: str | None = None,
) -> LLMResponse:
    """Один шаг обращения к LLM с передачей реестра инструментов."""
    if provider == "free_cloud":
        return _call_free_cloud_json(messages, tools)

    try:
        url, headers, model, timeout, label = _resolve_target(provider, api_key, endpoint_url, model_name)
    except ValueError as exc:
        return LLMResponse(error=str(exc), provider_label=provider)

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.1,
        "max_tokens": 1600,
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            res = client.post(url, json=payload, headers=headers)
    except Exception as exc:
        return LLMResponse(error=f"Сбой подключения к {label}: {exc}", provider_label=label)

    if res.status_code != 200:
        return LLMResponse(error=f"{label} вернул HTTP {res.status_code}: {res.text[:240]}", provider_label=label)

    try:
        data = res.json()
        msg = (data.get("choices") or [{}])[0].get("message") or {}
    except Exception as exc:
        return LLMResponse(error=f"Некорректный JSON-ответ от {label}: {exc}", provider_label=label)

    raw_calls = msg.get("tool_calls") or []
    parsed_calls: list[ToolCallRequest] = []
    for idx, call in enumerate(raw_calls):
        fn = call.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        parsed_calls.append(
            ToolCallRequest(
                id=str(call.get("id") or f"call_{idx + 1}"),
                name=name,
                arguments=_parse_args(fn.get("arguments")),
            )
        )

    content = _strip_think((msg.get("content") or "").strip()) or None
    if not parsed_calls and content:
        fallback_tc = _extract_json_tool_call(content)
        if fallback_tc is not None:
            parsed_calls = [fallback_tc]
            content = None

    return LLMResponse(content=content, tool_calls=parsed_calls, provider_label=label)
