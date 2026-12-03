"""Профессиональный минималистичный интерфейс контура управления (Harness), скиллов и журнала JSONL."""
import json
from typing import Any

import streamlit as st

from .engine import AgentHarness, HarnessState
from .permissions import load_permissions
from .skills import SkillManager
from .trace import list_trace_files, load_trace

_DECISION_BADGE = {
    "allow": ("разрешено", "#047857", "#ECFDF5", "#A7F3D0"),
    "approved_by_user": ("подтверждено", "#047857", "#ECFDF5", "#A7F3D0"),
    "ask": ("ждёт подтверждения", "#B45309", "#FFFBEB", "#FDE68A"),
    "deny": ("запрещено", "#B91C1C", "#FEF2F2", "#FECACA"),
    "rejected_by_user": ("отклонено пользователем", "#B91C1C", "#FEF2F2", "#FECACA"),
    "unknown_tool_rejected": ("неизвестный инструмент", "#B91C1C", "#FEF2F2", "#FECACA"),
    "schema_rejected": ("ошибка схемы", "#B91C1C", "#FEF2F2", "#FECACA"),
    "finish": ("завершено", "#0369A1", "#F0F9FF", "#BAE6FD"),
    "limit": ("лимит шагов", "#6D28D9", "#F5F3FF", "#DDD6FE"),
    "error": ("ошибка", "#B91C1C", "#FEF2F2", "#FECACA"),
}

_STOP_LABELS = {
    "completed": "Завершено",
    "awaiting_approval": "Ожидает подтверждения",
    "max_steps_reached": "Достигнут лимит шагов",
    "llm_error": "Ошибка модели",
}


def _pill(text: str, color: str, bg: str, border: str) -> str:
    return (
        f'<span style="display:inline-block;padding:2px 9px;border-radius:999px;'
        f'font-size:0.72rem;font-weight:600;font-family:JetBrains Mono,monospace;'
        f'color:{color};background:{bg};border:1px solid {border};">{text}</span>'
    )


def render_trace_records(records: list[dict[str, Any]], *, show_raw: bool = True) -> None:
    """Отрисовывает пошаговый журнал JSONL и исходные строки."""
    if not records:
        st.caption("Записей в журнале пока нет.")
        return

    for rec in records:
        dec = str(rec.get("decision") or "allow")
        label, color, bg, border = _DECISION_BADGE.get(dec, (dec, "#334155", "#F8FAFC", "#CBD5E1"))
        tool_name = rec.get("tool") or "Итоговый ответ"
        stop_reason = rec.get("stop_reason")
        hook = rec.get("hook") or {}
        pii_tag = (
            " " + _pill("ПДн скрыты", "#0F766E", "#F0FDFA", "#99F6E4")
            if hook.get("pii_redacted")
            else ""
        )
        stop_tag = (
            " " + _pill(_STOP_LABELS.get(stop_reason, stop_reason), "#475569", "#F1F5F9", "#CBD5E1")
            if stop_reason
            else ""
        )

        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:10px 0 4px 0;">'
            f'<span style="font-family:JetBrains Mono,monospace;font-size:0.78rem;color:#64748B;">Шаг {rec.get("step")}</span>'
            f'<strong style="font-size:0.88rem;color:#0F172A;">{tool_name}</strong>'
            f'{_pill(label, color, bg, border)}{pii_tag}{stop_tag}'
            f"</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Подробности шага", expanded=(dec in ("ask", "deny", "unknown_tool_rejected", "schema_rejected"))):
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Входные аргументы")
                st.json(rec.get("arguments") or {})
            with c2:
                st.caption("Результат")
                st.json(rec.get("result") if isinstance(rec.get("result"), (dict, list)) else {"value": rec.get("result")})
            if hook:
                st.caption("Проверка персональных данных")
                st.json(hook)

    if show_raw:
        raw_jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
        with st.expander("Исходный файл JSONL (одна строка на шаг)"):
            st.code(raw_jsonl, language="json")
            st.download_button(
                "Скачать трассу (.jsonl)",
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
    """Рабочий экран контура управления (Harness): задачи, подтверждение действий и журнал."""
    st.markdown(
        """
        <div class="min-header">
            <h1>Контур управления (Harness)</h1>
            <p>Контролируемое выполнение клинических расчётов, аудита заключений и поиска литературы с ограничением шагов, проверкой прав доступа и записью трассы в JSONL.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_s1, col_s2, col_s3 = st.columns([1.0, 1.4, 1.6])
    with col_s1:
        max_steps = st.number_input("Лимит шагов", min_value=1, max_value=15, value=6, step=1)
    with col_s2:
        policy = load_permissions()
        ask_tools = [k for k, v in policy.tools.items() if v == "ask"]
        st.caption("Требуют подтверждения (ask)")
        st.code(", ".join(ask_tools), language=None)
    with col_s3:
        sm = SkillManager()
        st.caption("Подключённые скиллы")
        st.code(", ".join(s["name"] for s in sm.catalog()), language=None)

    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("Оценка РМЖ: Nottingham + ИГХ", use_container_width=True):
            st.session_state["harness_prefill"] = (
                "Оцени инвазивный РМЖ через скилл breast-cancer-ihc-grading: "
                "tubules=2, nuclei=3, mitoses=2, ER Allred proportion=5 intensity=3, PR=60%, Ki-67=28%, HER2=2+ (FISH не выполнен)."
            )
    with p2:
        if st.button("Аудит заключения и удаление ПДн", use_container_width=True):
            st.session_state["harness_prefill"] = (
                "Проверь и обезличь заключение через скилл pathology-report-audit: "
                "Пациентка: Иванова Анна Петровна, д.р. 12.04.1975, СНИЛС 123-456-789 01, тел. +7 (999) 123-45-67. "
                "Биоптат молочной железы: инвазивная протоковая карцинома, Nottingham G2, ER 8/8, HER2 2+."
            )
    with p3:
        if st.button("Поиск публикаций в PubMed", use_container_width=True):
            st.session_state["harness_prefill"] = (
                "Найди 2 свежие статьи в PubMed по HER2-low breast cancer и кратко резюмируй."
            )

    prefill = st.session_state.pop("harness_prefill", "")
    query = st.text_area(
        "Запрос",
        value=prefill,
        height=88,
        placeholder="Введите параметры ИГХ, текст патоморфологического заключения или поисковый запрос...",
    )

    run_clicked = st.button("Выполнить", type="primary")
    if run_clicked and query.strip():
        harness = _make_harness(llm_cfg, int(max_steps))
        with st.spinner("Обработка запроса..."):
            st.session_state["harness_state"] = harness.start(query.strip())
            st.session_state["harness_max_steps"] = int(max_steps)

    state: HarnessState | None = st.session_state.get("harness_state")
    if state is None:
        return

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Идентификатор", state.run_id)
    m2.metric("Шаги", f"{state.step} / {state.max_steps}")
    m3.metric("Статус", _STOP_LABELS.get(state.stop_reason or "", state.stop_reason or "В работе"))
    m4.metric("Модель", state.provider_label or llm_cfg.get("model", "—"))

    if state.pending_approval is not None:
        pending = state.pending_approval
        st.warning(
            f"Выполнение приостановлено (политика `ask`): требуется подтверждение запуска инструмента **`{pending.tool_name}`**."
        )
        st.json(pending.arguments)
        b1, b2, _ = st.columns([1.2, 1, 2.8])
        with b1:
            if st.button("Подтвердить", type="primary", use_container_width=True):
                harness = _make_harness(llm_cfg, st.session_state.get("harness_max_steps", int(max_steps)))
                with st.spinner("Выполнение подтверждённого действия..."):
                    st.session_state["harness_state"] = harness.resume(state, approved=True)
                st.rerun()
        with b2:
            if st.button("Отклонить", use_container_width=True):
                harness = _make_harness(llm_cfg, st.session_state.get("harness_max_steps", int(max_steps)))
                with st.spinner("Фиксация отказа..."):
                    st.session_state["harness_state"] = harness.resume(state, approved=False)
                st.rerun()

    if state.final_answer:
        st.markdown("#### Результат")
        st.markdown(state.final_answer)

    st.markdown("#### Журнал шагов (JSONL)")
    render_trace_records(state.trace_records, show_raw=True)


def render_traces_and_skills() -> None:
    """Раздел просмотра сохранённых трасс JSONL, скиллов и матрицы прав."""
    st.markdown(
        """
        <div class="min-header">
            <h1>Трассы и скиллы</h1>
            <p>Просмотр сохранённых запусков в формате JSONL, спецификаций скиллов (уровни 1 и 2) и политики доступа к инструментам.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_traces, tab_skills, tab_perms = st.tabs(["Журнал JSONL", "Скиллы", "Права доступа"])

    with tab_traces:
        files = list_trace_files()
        if not files:
            st.info("Сохранённых трасс пока нет. Выполните запрос в разделе «Контур (Harness)».")
        else:
            selected = st.selectbox(
                "Файл трассы",
                options=files,
                format_func=lambda p: f"{p.name} ({p.stat().st_size} Б)",
            )
            records = load_trace(selected)
            st.caption(f"Файл: `{selected}` · записей: {len(records)}")
            render_trace_records(records, show_raw=True)

    with tab_skills:
        sm = SkillManager()
        catalog = sm.catalog()
        st.markdown("##### Уровень 1 — Каталог скиллов")
        st.json(catalog)
        if catalog:
            skill_name = st.selectbox("Уровень 2 — Инструкция SKILL.md", [s["name"] for s in catalog])
            detail = sm.read_skill(skill_name)
            st.caption(f"Скрипты в `{skill_name}/scripts/`: {', '.join(detail['scripts']) or 'нет'}")
            st.markdown(detail["instructions"])

    with tab_perms:
        policy = load_permissions()
        st.caption(f"Файл конфигурации: `{policy.source_path}` · Право по умолчанию: `{policy.default}`")
        rows = [{"Инструмент": k, "Право": v} for k, v in policy.tools.items()]
        st.table(rows)
