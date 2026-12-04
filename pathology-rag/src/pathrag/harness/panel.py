"""Интерфейс контура управления (Harness), скиллов и просмотра трасс JSONL."""
import json
from typing import Any

import streamlit as st

from .engine import AgentHarness, HarnessState
from .permissions import load_permissions
from .skills import SkillManager
from .trace import list_trace_files, load_trace

_DECISION_LABEL = {
    "allow": "allow",
    "approved_by_user": "подтверждено",
    "ask": "ожидает подтверждения (ask)",
    "deny": "запрещено (deny)",
    "rejected_by_user": "отклонено пользователем",
    "unknown_tool_rejected": "неизвестный инструмент",
    "schema_rejected": "ошибка схемы",
    "finish": "завершено",
    "limit": "достигнут лимит шагов",
    "error": "ошибка",
}

_STOP_LABELS = {
    "completed": "Завершено",
    "awaiting_approval": "Ожидает подтверждения",
    "max_steps_reached": "Лимит шагов",
    "llm_error": "Ошибка модели",
}


def render_trace_records(records: list[dict[str, Any]], *, show_raw: bool = True) -> None:
    """Выводит таблицу шагов, детали каждого оборота и исходный JSONL."""
    if not records:
        st.caption("Записей в журнале нет.")
        return

    summary_rows = []
    for rec in records:
        hook = rec.get("hook") or {}
        summary_rows.append({
            "Шаг": rec.get("step"),
            "Инструмент": rec.get("tool") or "—",
            "Решение": _DECISION_LABEL.get(str(rec.get("decision") or ""), str(rec.get("decision") or "")),
            "ПДн скрыты": "да" if hook.get("pii_redacted") else "нет",
            "Причина остановки": _STOP_LABELS.get(rec.get("stop_reason") or "", rec.get("stop_reason") or "—"),
        })
    st.dataframe(summary_rows, use_container_width=True, hide_index=True)

    for rec in records:
        step = rec.get("step")
        tool_name = rec.get("tool") or "Итоговый ответ"
        dec = _DECISION_LABEL.get(str(rec.get("decision") or ""), str(rec.get("decision") or ""))
        expanded = rec.get("decision") in ("ask", "deny", "unknown_tool_rejected", "schema_rejected")
        with st.expander(f"Шаг {step} · {tool_name} ({dec})", expanded=expanded):
            col_a, col_r = st.columns(2)
            with col_a:
                st.caption("Аргументы")
                st.json(rec.get("arguments") or {})
            with col_r:
                st.caption("Результат")
                res = rec.get("result")
                st.json(res if isinstance(res, (dict, list)) else {"value": res})
            if rec.get("hook"):
                st.caption("Хук проверки ПДн")
                st.json(rec["hook"])

    if show_raw:
        raw_jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
        with st.expander("Файл трассы (JSONL)"):
            st.code(raw_jsonl, language="json")
            st.download_button(
                "Скачать .jsonl",
                data=raw_jsonl,
                file_name=f"{records[0].get('run_id', 'trace')}.jsonl",
                mime="application/x-ndjson",
            )


def _make_harness(llm_cfg: dict[str, Any], max_steps: int) -> AgentHarness:
    provider = llm_cfg.get("provider") or "tbank_local"
    if provider in ("autonomous", "gigachat"):
        provider = "free_cloud"
    return AgentHarness(
        max_steps=max_steps,
        provider=provider,
        api_key=llm_cfg.get("api_key"),
        endpoint_url=llm_cfg.get("endpoint"),
        model_name=llm_cfg.get("model"),
    )


def render_harness_workspace(llm_cfg: dict[str, Any]) -> None:
    """Рабочая вкладка контура управления (Harness)."""
    st.title("Контур управления (Harness)")
    st.caption("Выполнение запросов с лимитом шагов, проверкой JSON-схем, правами allow/ask/deny и трассой JSONL.")

    policy = load_permissions()
    sm = SkillManager()
    ask_tools = [k for k, v in policy.tools.items() if v == "ask"]

    c_steps, c_ask, c_skills = st.columns([1, 2, 2])
    with c_steps:
        max_steps = st.number_input("Лимит шагов", min_value=1, max_value=15, value=6, step=1)
    with c_ask:
        st.caption("Право ask (пауза на подтверждение)")
        st.code(", ".join(ask_tools), language=None)
    with c_skills:
        st.caption("Скиллы (Уровень 1)")
        st.code(", ".join(s["name"] for s in sm.catalog()), language=None)

    if "harness_query" not in st.session_state:
        st.session_state["harness_query"] = ""

    st.caption("Примеры запросов")
    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("Оценка РМЖ (Nottingham + ИГХ)", use_container_width=True):
            st.session_state["harness_query"] = (
                "Оцени инвазивный РМЖ через скилл breast-cancer-ihc-grading: "
                "tubules=2, nuclei=3, mitoses=2, ER Allred proportion=5 intensity=3, PR=60%, Ki-67=28%, HER2=2+ (FISH не выполнен)."
            )
    with p2:
        if st.button("Аудит заключения и удаление ПДн", use_container_width=True):
            st.session_state["harness_query"] = (
                "Проверь и обезличь заключение через скилл pathology-report-audit: "
                "Пациентка: Иванова Анна Петровна, д.р. 12.04.1975, СНИЛС 123-456-789 01, тел. +7 (999) 123-45-67. "
                "Биоптат молочной железы: инвазивная протоковая карцинома, Nottingham G2, ER 8/8, HER2 2+."
            )
    with p3:
        if st.button("Поиск статей в PubMed", use_container_width=True):
            st.session_state["harness_query"] = (
                "Найди 2 свежие статьи в PubMed по HER2-low breast cancer и кратко резюмируй."
            )

    query = st.text_area("Запрос", key="harness_query", height=90, placeholder="Введите текст запроса...")

    if st.button("Выполнить", type="primary"):
        if not query.strip():
            st.warning("Введите запрос или выберите один из примеров выше.")
        else:
            harness = _make_harness(llm_cfg, int(max_steps))
            with st.spinner("Выполнение..."):
                st.session_state["harness_state"] = harness.start(query.strip())
                st.session_state["harness_max_steps"] = int(max_steps)

    state: HarnessState | None = st.session_state.get("harness_state")
    if state is None:
        return

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Запуск", state.run_id)
    m2.metric("Шаги", f"{state.step} / {state.max_steps}")
    m3.metric("Статус", _STOP_LABELS.get(state.stop_reason or "", state.stop_reason or "В работе"))
    m4.metric("Модель", state.provider_label or llm_cfg.get("model", "—"))

    if state.pending_approval is not None:
        pending = state.pending_approval
        with st.container(border=True):
            st.warning(f"Требуется подтверждение запуска инструмента `{pending.tool_name}` (право `ask`).")
            st.json(pending.arguments)
            b1, b2, _ = st.columns([1, 1, 3])
            with b1:
                if st.button("Подтвердить", type="primary", use_container_width=True):
                    harness = _make_harness(llm_cfg, st.session_state.get("harness_max_steps", int(max_steps)))
                    with st.spinner("Выполнение..."):
                        st.session_state["harness_state"] = harness.resume(state, approved=True)
                    st.rerun()
            with b2:
                if st.button("Отклонить", use_container_width=True):
                    harness = _make_harness(llm_cfg, st.session_state.get("harness_max_steps", int(max_steps)))
                    with st.spinner("Фиксация отказа..."):
                        st.session_state["harness_state"] = harness.resume(state, approved=False)
                    st.rerun()

    if state.final_answer:
        st.subheader("Результат")
        st.markdown(state.final_answer)

    st.subheader("Трасса запуска (JSONL)")
    render_trace_records(state.trace_records, show_raw=True)


def render_traces_and_skills() -> None:
    """Просмотр сохранённых JSONL-трасс, скиллов и прав доступа."""
    st.title("Трассы и скиллы")

    tab_traces, tab_skills, tab_perms = st.tabs(["Трассы JSONL", "Скиллы", "Права доступа"])

    with tab_traces:
        files = list_trace_files()
        if not files:
            st.info("Сохранённых трасс пока нет.")
        else:
            selected = st.selectbox(
                "Файл трассы",
                options=files,
                format_func=lambda p: f"{p.name} ({p.stat().st_size} Б)",
            )
            records = load_trace(selected)
            st.caption(f"Путь: `{selected}` · записей: {len(records)}")
            render_trace_records(records, show_raw=True)

    with tab_skills:
        sm = SkillManager()
        catalog = sm.catalog()
        st.subheader("Уровень 1 — каталог")
        st.dataframe(
            [{"Скилл": s["name"], "Скрипты": ", ".join(s["scripts"]), "Описание": s["description"]} for s in catalog],
            use_container_width=True,
            hide_index=True,
        )
        if catalog:
            st.subheader("Уровень 2 — инструкция SKILL.md")
            skill_name = st.selectbox("Скилл", [s["name"] for s in catalog])
            detail = sm.read_skill(skill_name)
            st.caption(f"Директория scripts/: {', '.join(detail['scripts']) or 'нет'}")
            st.markdown(detail["instructions"])

    with tab_perms:
        policy = load_permissions()
        st.caption(f"Файл: `{policy.source_path}` · значение по умолчанию: `{policy.default}`")
        st.dataframe(
            [{"Инструмент": k, "Право": v} for k, v in policy.tools.items()],
            use_container_width=True,
            hide_index=True,
        )
