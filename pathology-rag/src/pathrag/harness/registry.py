"""Реестр инструментов Agent Harness со строгой JSON-Schema валидацией (additionalProperties: false)."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from jsonschema import Draft202012Validator

from ..mcp_calculators import calculators
from ..retrieval.external_search import search_pubmed
from ..retrieval.hybrid_retriever import retrieve
from ..retrieval.image_retriever import search_pathology_images
from ..retrieval.legal_kb import search_gost_standards
from .skills import SkillManager


class UnknownToolError(Exception):
    """Инструмент отсутствует в реестре."""


class ToolSchemaError(Exception):
    """Аргументы инструмента не соответствуют JSON-схеме."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _assert_additional_properties_false(schema: dict[str, Any], path: str = "$") -> None:
    """Гарантирует, что все object-схемы содержат additionalProperties: false."""
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is not False:
            raise ValueError(f"Схема инструмента ({path}) обязана задавать additionalProperties: false")
        for key, prop in (schema.get("properties") or {}).items():
            if isinstance(prop, dict):
                _assert_additional_properties_false(prop, f"{path}.{key}")


class ToolRegistry:
    """Строгий реестр инструментов: отклоняет неизвестные имена и лишние аргументы."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._validators: dict[str, Draft202012Validator] = {}

    def register(self, spec: ToolSpec) -> None:
        _assert_additional_properties_false(spec.parameters, spec.name)
        Draft202012Validator.check_schema(spec.parameters)
        self._tools[spec.name] = spec
        self._validators[spec.name] = Draft202012Validator(spec.parameters)

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise UnknownToolError(f"Неизвестный инструмент '{name}' отклонён реестром.")
        return self._tools[name]

    def validate(self, name: str, arguments: Any) -> dict[str, Any]:
        """Проверяет наличие инструмента и строгое соответствие аргументов схеме."""
        if name not in self._tools:
            raise UnknownToolError(f"Неизвестный инструмент '{name}' отклонён реестром.")
        if not isinstance(arguments, dict):
            raise ToolSchemaError(f"Аргументы '{name}' должны быть JSON-объектом, получено {type(arguments).__name__}.")
        errors = sorted(self._validators[name].iter_errors(arguments), key=lambda e: list(e.path))
        if errors:
            msg = "; ".join(e.message for e in errors)
            raise ToolSchemaError(f"Ошибка валидации аргументов '{name}': {msg}")
        return arguments

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        validated = self.validate(name, arguments)
        return self._tools[name].handler(validated)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec.openai_schema() for spec in self._tools.values()]

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "required": spec.parameters.get("required", []),
                "additionalProperties": spec.parameters.get("additionalProperties"),
            }
            for spec in self._tools.values()
        ]


def _read_external_text(url: str, max_chars: int = 3000) -> dict[str, Any]:
    if not url.startswith(("https://", "http://")):
        raise ValueError("URL должен начинаться с http:// или https://")
    with httpx.Client(timeout=10.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        text = resp.text[:max_chars]
    return {"url": url, "status_code": resp.status_code, "text": text}


def build_default_registry(skill_manager: SkillManager) -> ToolRegistry:
    """Создаёт реестр инструментов Pathology RAG + Skills со строгими схемами."""
    reg = ToolRegistry()

    reg.register(ToolSpec(
        name="skill_catalog",
        description="Получить каталог доступных скиллов (уровень 1: name, description, список скриптов).",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        handler=lambda _args: {"skills": skill_manager.catalog()},
    ))

    reg.register(ToolSpec(
        name="read_skill",
        description="Прочитать полную инструкцию SKILL.md выбранного скилла (уровень 2) перед его применением.",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 1, "description": "Имя скилла из каталога."}},
            "required": ["name"],
            "additionalProperties": False,
        },
        handler=lambda args: skill_manager.read_skill(args["name"]),
    ))

    reg.register(ToolSpec(
        name="run_script",
        description="Запустить детерминированный Python-скрипт строго из папки scripts/ указанного скилла.",
        parameters={
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "minLength": 1, "description": "Имя скилла."},
                "script_name": {"type": "string", "minLength": 1, "description": "Имя файла .py внутри scripts/."},
                "arguments": {
                    "type": ["string", "object"],
                    "description": "JSON-объект или JSON-строка с входными параметрами скрипта.",
                },
            },
            "required": ["skill_name", "script_name", "arguments"],
            "additionalProperties": False,
        },
        handler=lambda args: skill_manager.run_script(
            args["skill_name"], args["script_name"], args["arguments"]
        ),
    ))

    reg.register(ToolSpec(
        name="search_corpus",
        description="Поиск по локальному верифицированному корпусу патоморфологии (РМЖ ИГХ, общая патология).",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 2, "description": "Поисковый запрос."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 6, "description": "Количество фрагментов."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=lambda args: {
            "documents": [
                {
                    "title": d.get("title", ""),
                    "source": d.get("source", ""),
                    "text": (d.get("text") or "")[:900],
                }
                for d in retrieve(args["query"], top_k=args.get("top_k", 3))
            ]
        },
    ))

    reg.register(ToolSpec(
        name="search_images",
        description="Поиск микропрепаратов и WSI-слайдов по гистологическому описанию.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 2},
                "k": {"type": "integer", "minimum": 1, "maximum": 4},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=lambda args: {"images": search_pathology_images(args["query"], k=args.get("k", 2))},
    ))

    reg.register(ToolSpec(
        name="search_gost",
        description="Поиск по нормативной базе ГОСТ и регуляторике медицинского ПО (Non-SaMD, Росздравнадзор, Роспатент).",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 2}},
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=lambda args: {"standards": search_gost_standards(args["query"])[:4]},
    ))

    reg.register(ToolSpec(
        name="nottingham_calc",
        description="Ноттингемская шкала злокачественности РМЖ (tubules, nuclei, mitoses по 1..3).",
        parameters={
            "type": "object",
            "properties": {
                "tubules": {"type": "integer", "minimum": 1, "maximum": 3},
                "nuclei": {"type": "integer", "minimum": 1, "maximum": 3},
                "mitoses": {"type": "integer", "minimum": 1, "maximum": 3},
            },
            "required": ["tubules", "nuclei", "mitoses"],
            "additionalProperties": False,
        },
        handler=lambda args: calculators.nottingham(args["tubules"], args["nuclei"], args["mitoses"]),
    ))

    reg.register(ToolSpec(
        name="ki67_calc",
        description="Расчёт индекса пролиферации Ki-67 по количеству положительных и общих клеток.",
        parameters={
            "type": "object",
            "properties": {
                "positive": {"type": "integer", "minimum": 0},
                "total": {"type": "integer", "minimum": 1},
            },
            "required": ["positive", "total"],
            "additionalProperties": False,
        },
        handler=lambda args: calculators.ki67(args["positive"], args["total"]),
    ))

    reg.register(ToolSpec(
        name="gleason_calc",
        description="Оценка аденокарциномы простаты по шкале Глисона и ISUP Grade Group.",
        parameters={
            "type": "object",
            "properties": {
                "primary": {"type": "integer", "minimum": 3, "maximum": 5},
                "secondary": {"type": "integer", "minimum": 3, "maximum": 5},
            },
            "required": ["primary", "secondary"],
            "additionalProperties": False,
        },
        handler=lambda args: calculators.gleason(args["primary"], args["secondary"]),
    ))

    reg.register(ToolSpec(
        name="allred_calc",
        description="Шкала Allred для оценки рецепторов ER/PR при раке молочной железы.",
        parameters={
            "type": "object",
            "properties": {
                "proportion": {"type": "integer", "minimum": 0, "maximum": 5},
                "intensity": {"type": "integer", "minimum": 0, "maximum": 3},
            },
            "required": ["proportion", "intensity"],
            "additionalProperties": False,
        },
        handler=lambda args: calculators.allred(args["proportion"], args["intensity"]),
    ))

    reg.register(ToolSpec(
        name="search_pubmed",
        description="Поиск научных публикаций во внешней базе PubMed (NCBI). Требует подтверждения человека.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 2, "description": "Поисковый запрос на английском."},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=lambda args: {"articles": search_pubmed(args["query"], max_results=args.get("max_results", 3))},
    ))

    reg.register(ToolSpec(
        name="read_external_text",
        description="Чтение внешнего веб-текста по HTTP(S) URL. После чтения срабатывает хук очистки ПДн.",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "minLength": 10},
                "max_chars": {"type": "integer", "minimum": 200, "maximum": 5000},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        handler=lambda args: _read_external_text(args["url"], max_chars=args.get("max_chars", 2500)),
    ))

    return reg
