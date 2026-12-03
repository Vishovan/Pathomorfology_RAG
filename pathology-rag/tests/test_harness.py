"""Тесты Agent Harness и скиллов agentskills.io."""
import json
from pathlib import Path

import pytest

from pathrag.harness import (
    AgentHarness,
    SkillError,
    SkillManager,
    ToolRegistry,
    ToolSchemaError,
    ToolSpec,
    UnknownToolError,
    build_default_registry,
    load_permissions,
    load_trace,
    post_external_read_hook,
)
from pathrag.harness.llm_orchestrator import LLMResponse, ToolCallRequest


def _seq_llm(responses: list[LLMResponse]):
    it = iter(responses)

    def _fn(_messages, _tools):
        return next(it)

    return _fn


# --------------------------------------------------------------------------- Скиллы
def test_skills_scan_catalog_read_and_run_script():
    sm = SkillManager()
    scanned = sm.scan()
    assert "breast-cancer-ihc-grading" in scanned
    assert "pathology-report-audit" in scanned

    # Уровень 1: каталог (только метаданные)
    cat = sm.catalog()
    names = {c["name"] for c in cat}
    assert {"breast-cancer-ihc-grading", "pathology-report-audit"} <= names
    assert all("instructions" not in c for c in cat)

    # Уровень 2: полный SKILL.md с разделом «Нельзя»
    detail = sm.read_skill("breast-cancer-ihc-grading")
    assert "## Нельзя" in detail["instructions"]
    assert "grade_breast_ihc.py" in detail["scripts"]

    # Детерминированный запуск скрипта из scripts/ своего скилла
    res = sm.run_script(
        "breast-cancer-ihc-grading",
        "grade_breast_ihc.py",
        {"tubules": 2, "nuclei": 3, "mitoses": 2, "er_proportion": 5, "er_intensity": 3, "ki67_percent": 28, "her2_ihc": "2+", "her2_fish": "negative"},
    )
    assert res["returncode"] == 0
    assert res["output"]["nottingham"]["grade"] == "G2"
    assert res["output"]["surrogate_subtype"] == "Luminal B-like (HER2-negative)"


def test_run_script_blocks_path_traversal_and_foreign_scripts():
    sm = SkillManager()
    with pytest.raises(SkillError):
        sm.run_script("breast-cancer-ihc-grading", "../SKILL.md", "{}")
    with pytest.raises(SkillError):
        sm.run_script("breast-cancer-ihc-grading", "/etc/passwd", "{}")
    with pytest.raises(SkillError):
        sm.run_script("breast-cancer-ihc-grading", "audit_report.py", "{}")


# --------------------------------------------------------------------------- Реестр и схемы
def test_registry_enforces_additional_properties_false_and_rejects_unknown():
    sm = SkillManager()
    reg = build_default_registry(sm)

    # Все схемы в реестре обязаны иметь additionalProperties: false
    for item in reg.summary():
        assert item["additionalProperties"] is False

    # Попытка зарегистрировать схему без additionalProperties: false отклоняется
    bad_reg = ToolRegistry()
    with pytest.raises(ValueError):
        bad_reg.register(ToolSpec(
            name="loose",
            description="bad",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}},
            handler=lambda a: a,
        ))

    # Неизвестный инструмент отклоняется
    with pytest.raises(UnknownToolError):
        reg.validate("nonexistent_tool", {})

    # Лишний аргумент отклоняется (additionalProperties: false)
    with pytest.raises(ToolSchemaError):
        reg.validate("nottingham_calc", {"tubules": 2, "nuclei": 2, "mitoses": 2, "extra": 99})


# --------------------------------------------------------------------------- Права allow / ask / deny и пауза
def test_permissions_loaded_from_file():
    policy = load_permissions()
    assert policy.check("nottingham_calc") == "allow"
    assert policy.check("run_script") == "ask"
    assert policy.check("search_pubmed") == "ask"
    assert policy.check("shell_exec") == "deny"
    assert policy.check("totally_unknown_tool") == "deny"


def test_harness_ask_pauses_and_resumes_with_approval(tmp_path: Path):
    llm = _seq_llm([
        LLMResponse(tool_calls=[ToolCallRequest(
            id="c1",
            name="run_script",
            arguments={
                "skill_name": "breast-cancer-ihc-grading",
                "script_name": "grade_breast_ihc.py",
                "arguments": json.dumps({"tubules": 1, "nuclei": 2, "mitoses": 1}),
            },
        )]),
        LLMResponse(content="Итоговая градация: Nottingham G1 (4 балла)."),
    ])

    harness = AgentHarness(traces_dir=tmp_path, max_steps=5, llm_fn=llm)
    state = harness.start("Посчитай Nottingham 1, 2, 1")

    # Цикл остановился и ждёт человека
    assert state.stop_reason == "awaiting_approval"
    assert state.pending_approval is not None
    assert state.pending_approval.tool_name == "run_script"

    # Человек подтверждает -> цикл продолжает и завершается
    final_state = harness.resume(state, approved=True)
    assert final_state.stop_reason == "completed"
    assert final_state.pending_approval is None
    assert "G1" in (final_state.final_answer or "")

    # Проверяем JSONL: одна строка на оборот, все поля на месте
    rows = load_trace(final_state.trace_path)
    assert len(rows) == 3  # ask -> approved_by_user -> finish
    for row in rows:
        for key in ("step", "tool", "arguments", "result", "stop_reason"):
            assert key in row
    assert rows[0]["decision"] == "ask"
    assert rows[0]["stop_reason"] == "awaiting_approval"
    assert rows[1]["decision"] == "approved_by_user"
    assert rows[2]["stop_reason"] == "completed"


def test_harness_rejects_unknown_and_denied_and_stops_on_max_steps(tmp_path: Path):
    llm = _seq_llm([
        LLMResponse(tool_calls=[ToolCallRequest(id="c1", name="hack_system", arguments={})]),
        LLMResponse(tool_calls=[ToolCallRequest(id="c2", name="nottingham_calc", arguments={"tubules": 2, "nuclei": 2, "mitoses": 2, "bad_arg": 1})]),
    ])
    harness = AgentHarness(traces_dir=tmp_path, max_steps=2, llm_fn=llm)
    state = harness.start("Тест ограничений")

    assert state.stop_reason == "max_steps_reached"
    rows = load_trace(state.trace_path)
    assert rows[0]["decision"] == "unknown_tool_rejected"
    assert rows[1]["decision"] == "schema_rejected"
    assert rows[-1]["stop_reason"] == "max_steps_reached"


# --------------------------------------------------------------------------- Хук ПДн и чистота трассы JSONL
def test_post_read_hook_and_trace_never_store_pii(tmp_path: Path):
    sample = (
        "Пациентка: Иванова Анна Петровна, д.р. 12.04.1975, "
        "СНИЛС 123-456-789 01, тел. +7 (999) 123-45-67, email test@clinic.ru. "
        "Биоптат молочной железы: инвазивная протоковая карцинома G2."
    )
    sanitized, report = post_external_read_hook("read_external_text", {"text": sample})
    assert report.triggered is True
    assert report.pii_redacted is True
    assert "Иванова" not in sanitized["text"]
    assert "123-456-789 01" not in sanitized["text"]
    assert "test@clinic.ru" not in sanitized["text"]

    # Проверяем через полный цикл харнесса: сырые ПДн не попадают в .jsonl файл
    llm = _seq_llm([
        LLMResponse(tool_calls=[ToolCallRequest(
            id="c1",
            name="search_corpus",
            arguments={"query": sample},
        )]),
        LLMResponse(content="Ответ без ПДн."),
    ])
    harness = AgentHarness(traces_dir=tmp_path, max_steps=4, llm_fn=llm)
    state = harness.start(sample)
    raw_trace = state.trace_path.read_text(encoding="utf-8")
    assert "Иванова" not in raw_trace
    assert "123-456-789 01" not in raw_trace
    assert "999" not in raw_trace
    assert "test@clinic.ru" not in raw_trace
    assert "[REDACTED_SNILS]" in raw_trace
