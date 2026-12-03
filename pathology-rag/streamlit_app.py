"""Веб-интерфейс Pathology RAG: контур управления (Harness), справочный поиск (RAG), MCP и трассы JSONL."""
import html
import re
import sys
from pathlib import Path
from typing import Any

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR / "src"))

import streamlit as st

try:
    from pathrag.agent import ask_agent
    from pathrag.agent.llm import (
        get_secret_or_env,
        is_local_ollama_available,
        list_local_ollama_models,
        test_llm_connection,
    )
    from pathrag.harness.panel import render_harness_workspace, render_traces_and_skills
except ImportError as e:
    st.error(f"Ошибка импорта модулей Pathology RAG: {e}")
    st.stop()


def _btn_stretch(label: str, **kwargs) -> bool:
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)


def _img_stretch(src: Any, caption: str | None = None) -> None:
    try:
        st.image(src, caption=caption, width="stretch")
    except TypeError:
        st.image(src, caption=caption, use_container_width=True)


# -----------------------------------------------------------------------------
# 1. Страница и строгий минималистичный стиль
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Pathology RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg: #FFFFFF;
        --surface: #F8FAFC;
        --border: #E2E8F0;
        --border-strong: #CBD5E1;
        --text: #0F172A;
        --muted: #475569;
        --subtle: #64748B;
        --accent: #0284C7;
        --accent-soft: #F0F9FF;
        --radius: 8px;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        color: var(--text) !important;
        background-color: var(--bg) !important;
        -webkit-font-smoothing: antialiased;
    }

    #MainMenu, footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}
    .block-container {padding-top: 2rem; padding-bottom: 4rem; max-width: 1020px;}

    section[data-testid="stSidebar"] {
        background: var(--surface) !important;
        border-right: 1px solid var(--border) !important;
    }
    section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4 {
        font-size: 0.72rem !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--subtle) !important;
        font-weight: 600 !important;
    }
    hr {border-color: var(--border) !important;}

    .min-header {
        padding-bottom: 16px;
        margin-bottom: 20px;
        border-bottom: 1px solid var(--border);
    }
    .min-header h1 {
        font-size: 1.75rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
        color: var(--text) !important;
        margin: 0 0 6px 0 !important;
        line-height: 1.25 !important;
    }
    .min-header p {
        margin: 0;
        color: var(--muted);
        font-size: 0.9rem;
        max-width: 720px;
        line-height: 1.55;
    }

    .stButton > button {
        border-radius: var(--radius) !important;
        border: 1px solid var(--border) !important;
        background: #FFFFFF !important;
        color: var(--text) !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        padding: 0.48rem 0.9rem !important;
        box-shadow: none !important;
        transition: border-color 0.15s ease, background 0.15s ease;
    }
    .stButton > button:hover {
        border-color: var(--accent) !important;
        background: var(--accent-soft) !important;
        color: var(--accent) !important;
    }
    .stButton > button[kind="primary"] {
        background: var(--text) !important;
        color: #FFFFFF !important;
        border-color: var(--text) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: #1E293B !important;
        color: #FFFFFF !important;
        border-color: #1E293B !important;
    }

    div[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea {
        background: #FFFFFF !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
        color: var(--text) !important;
    }
    div[data-baseweb="select"] > div:focus-within, .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(2, 132, 199, 0.12) !important;
    }

    div[data-testid="stChatMessage"] {
        background: #FFFFFF !important;
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1rem 1.2rem;
        margin-bottom: 10px;
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: var(--surface) !important;
    }

    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 12px 14px;
    }
    div[data-testid="stExpander"] details {
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
        background: #FFFFFF;
    }

    .badge-chip {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 500;
        font-family: 'JetBrains Mono', monospace;
        color: #0369A1;
        background: #F0F9FF;
        border: 1px solid #BAE6FD;
        margin-right: 6px;
    }
    .notice-bar {
        margin-top: 12px;
        padding: 10px 14px;
        border-radius: var(--radius);
        border: 1px solid var(--border);
        background: var(--surface);
        font-size: 0.78rem;
        color: var(--subtle);
    }
    .micro-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 12px 14px;
        margin: 8px 0 12px 0;
        font-size: 0.84rem;
    }
    .cite-row {
        padding: 8px 0;
        border-bottom: 1px solid var(--border);
        font-size: 0.84rem;
    }
    .cite-row:last-child {border-bottom: none;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. Боковая панель: навигация и параметры модели
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("**Pathology RAG**")
    st.caption("Справочная система по патоморфологии")

    section = st.radio(
        "Раздел",
        ["Контур (Harness)", "Справочный поиск", "Калькуляторы (MCP)", "Трассы и скиллы"],
        label_visibility="collapsed",
    )
    st.divider()

    st.markdown("#### Языковая модель")
    llm_options_map = {
        "tbank_local": "Локальная Ollama",
        "groq": "Groq Cloud",
        "gemini": "Google Gemini",
        "openrouter": "OpenRouter",
        "free_cloud": "Публичное облако (без ключа)",
        "autonomous": "Офлайн (без LLM)",
    }

    _local_ollama_available = is_local_ollama_available()
    _ollama_models = list_local_ollama_models() if _local_ollama_available else []
    groq_secret = get_secret_or_env("GROQ_API_KEY")
    gemini_secret = get_secret_or_env("GEMINI_API_KEY")
    openrouter_secret = get_secret_or_env("OPENROUTER_API_KEY")

    if _local_ollama_available:
        default_llm = "tbank_local"
    elif groq_secret:
        default_llm = "groq"
    elif gemini_secret:
        default_llm = "gemini"
    elif openrouter_secret:
        default_llm = "openrouter"
    else:
        default_llm = "free_cloud"

    selected_llm_key = st.selectbox(
        "Провайдер",
        options=list(llm_options_map.keys()),
        format_func=lambda k: llm_options_map[k],
        index=list(llm_options_map.keys()).index(default_llm),
    )

    api_key_val: str | None = None
    custom_endpoint = "http://localhost:11434/v1"
    custom_model_name = _ollama_models[0] if _ollama_models else "qwen2.5-coder:14b"

    if selected_llm_key == "tbank_local":
        custom_endpoint = st.text_input("Адрес сервера", value="http://localhost:11434/v1")
        model_choices = _ollama_models or ["qwen2.5-coder:14b", "llama3.1:8b", "t-tech/T-pro-it-2.1:q4_K_M", "qwen2.5-coder:32b"]
        custom_model_name = st.selectbox("Модель", model_choices)
        if _local_ollama_available:
            st.caption(f"Сервер активен · доступно моделей: {len(_ollama_models)}")
        else:
            st.warning("Ollama недоступна по адресу localhost:11434")
    elif selected_llm_key == "groq":
        api_key_val = st.text_input(
            "API-ключ Groq",
            value=groq_secret,
            type="password",
            placeholder="gsk_...",
        )
        custom_model_name = st.selectbox(
            "Модель",
            ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen-2.5-32b"],
        )
    elif selected_llm_key == "gemini":
        api_key_val = st.text_input(
            "API-ключ Gemini",
            value=gemini_secret,
            type="password",
            placeholder="AIza...",
        )
        custom_model_name = st.selectbox("Модель", ["gemini-2.0-flash", "gemini-2.5-flash"])
    elif selected_llm_key == "openrouter":
        api_key_val = st.text_input(
            "API-ключ OpenRouter",
            value=openrouter_secret,
            type="password",
            placeholder="sk-or-...",
        )
        custom_model_name = st.selectbox(
            "Модель",
            [
                "meta-llama/llama-3.3-70b-instruct:free",
                "qwen/qwen-2.5-72b-instruct:free",
                "google/gemini-2.0-flash-exp:free",
            ],
        )
    elif selected_llm_key == "free_cloud":
        st.caption("Подключение к публичному облачному серверу без API-ключа.")
    else:
        st.caption("Поиск и сборка ответа по локальной базе без обращения к LLM.")

    if selected_llm_key != "autonomous":
        if _btn_stretch("Проверить подключение"):
            with st.spinner("Проверка..."):
                ok, msg = test_llm_connection(
                    provider=selected_llm_key,
                    api_key=api_key_val,
                    endpoint_url=custom_endpoint,
                    model_name=custom_model_name,
                )
            (st.success if ok else st.warning)(msg)

    llm_cfg = {
        "provider": selected_llm_key,
        "api_key": api_key_val,
        "endpoint": custom_endpoint,
        "model": custom_model_name,
    }

    if section == "Справочный поиск":
        st.divider()
        st.markdown("#### Область поиска")
        mode_options = {
            "auto": "Автоматический выбор",
            "breast_cancer": "ИГХ молочной железы",
            "pathology": "Общая патоморфология",
            "images": "Микропрепараты (WSI)",
            "legal": "Стандарты ГОСТ",
            "literature": "PubMed / arXiv",
        }
        chosen_mode = st.radio(
            "Направление",
            options=list(mode_options.keys()),
            format_func=lambda k: mode_options[k],
            label_visibility="collapsed",
        )
    else:
        chosen_mode = "auto"

    st.divider()
    st.caption("Справочно-образовательная система (Non-SaMD). Не предназначена для постановки клинического диагноза.")


# -----------------------------------------------------------------------------
# 3. Маршрутизация разделов
# -----------------------------------------------------------------------------
if section == "Контур (Harness)":
    render_harness_workspace(llm_cfg)
    st.stop()

if section == "Калькуляторы (MCP)":
    from pathrag.mcp_calculators.panel import render as render_mcp

    render_mcp()
    st.stop()

if section == "Трассы и скиллы":
    render_traces_and_skills()
    st.stop()


# -----------------------------------------------------------------------------
# 4. Раздел: Справочный поиск (RAG)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="min-header">
        <h1>Справочный поиск</h1>
        <p>Поиск по клиническим рекомендациям ИГХ РМЖ (HER2, Ki-67, Allred), атласу микропрепаратов WSI и нормативной базе ГОСТ.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    if _btn_stretch("HER2 2+ и FISH"):
        st.session_state["active_preset"] = "Какие критерии оценки HER2 2+ при раке молочной железы и когда требуется подтверждающее тестирование FISH?"
with c2:
    if _btn_stretch("Ki-67 · Люминальные типы"):
        st.session_state["active_preset"] = "Как подсчитывается Ki-67 и какие пороговые значения разделяют люминальный А и В подтипы?"
with c3:
    if _btn_stretch("Микропрепарат: пневмония"):
        st.session_state["active_preset"] = "Покажи микропрепарат серого опеченения при крупозной пневмонии"
with c4:
    if _btn_stretch("ГОСТ и статус Non-SaMD"):
        st.session_state["active_preset"] = "Какие процедуры пройти (Роспатент, Минцифры, Росздравнадзор) и какие ГОСТы нужны для разработки ТЗ?"


def resolve_img_source(img_dict: dict) -> str | None:
    loc = img_dict.get("local_path")
    if loc and (CURRENT_DIR / loc).exists():
        return str(CURRENT_DIR / loc)
    return img_dict.get("image_url")


def _esc(value: Any, default: str = "") -> str:
    return html.escape(str(value if value not in (None, "") else default))


def _safe_url(url: Any) -> str:
    u = str(url or "").strip()
    return html.escape(u) if re.match(r"^https?://", u, re.IGNORECASE) else ""


def render_citations(citations: list[dict]) -> None:
    rows = []
    for i, c in enumerate(citations, 1):
        ref = str(c.get("reference") or "")
        url_m = re.search(r"https?://\S+", ref)
        url = _safe_url(c.get("url") or (url_m.group(0) if url_m else ""))
        meta = _esc(re.sub(r"https?://\S+", "", ref).strip(" ·"))
        link = f' · <a href="{url}" target="_blank" rel="noopener noreferrer">открыть ↗</a>' if url else ""
        rows.append(
            f'<div class="cite-row"><strong>{i}. {_esc(c.get("source"))}</strong><br>'
            f'<span style="color:#64748B;">{_esc(c.get("title"))}{" · " + meta if meta else ""}{link}</span></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_images(images: list[dict]) -> None:
    if not images:
        return
    cols = st.columns(min(len(images), 2))
    for i, img in enumerate(images[:4]):
        with cols[i % 2]:
            caption = img.get("title", "Микропрепарат")
            src = resolve_img_source(img)
            if src:
                try:
                    _img_stretch(src, caption=caption)
                except Exception:
                    if img.get("image_url") and img.get("image_url") != src:
                        _img_stretch(img["image_url"], caption=caption)
            wsi_link = _safe_url(img.get("wsi_url") or img.get("image_url"))
            link_html = f'<a href="{wsi_link}" target="_blank" rel="noopener noreferrer">Открыть WSI ↗</a>' if wsi_link else ""
            st.markdown(
                f'<div class="micro-card"><strong>{_esc(caption)}</strong><br>'
                f'<span style="color:#64748B;">{_esc(img.get("organ"), "-")} · {_esc(img.get("stain"), "H&E")} · {_esc(img.get("magnification"), "-")}</span><br>'
                f'{_esc(img.get("caption"))}<br>{link_html}</div>',
                unsafe_allow_html=True,
            )


def render_message(msg: dict) -> None:
    if msg["role"] == "assistant" and msg.get("intent") and msg["intent"] != "system_welcome":
        chips = [f'<span class="badge-chip">{_esc(msg["intent"])}</span>']
        if msg.get("llm_used"):
            chips.append(f'<span class="badge-chip">{_esc(msg["llm_used"])}</span>')
        st.markdown(" ".join(chips), unsafe_allow_html=True)

    st.markdown(msg["content"])
    render_images(msg.get("images") or [])

    citations = msg.get("citations") or []
    if citations:
        with st.expander(f"Источники ({len(citations)})"):
            render_citations(citations)

    if msg.get("disclaimer"):
        st.markdown(f'<div class="notice-bar">{_esc(msg["disclaimer"])}</div>', unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Введите вопрос по иммуногистохимии РМЖ, общей патоморфологии, микропрепаратам WSI или стандартам ГОСТ, либо выберите готовый запрос выше.",
            "intent": "system_welcome",
            "images": [],
            "citations": [],
            "disclaimer": "Справочно-образовательная система (Non-SaMD).",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        render_message(msg)

prompt_input = st.chat_input("Введите запрос по патоморфологии, ИГХ, WSI или ГОСТ...")
preset = st.session_state.pop("active_preset", None)
if not prompt_input and preset:
    prompt_input = preset

if prompt_input:
    user_msg = {"role": "user", "content": prompt_input}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        render_message(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("Поиск и формирование ответа..."):
            use_llm_flag = selected_llm_key != "autonomous"
            try:
                result = ask_agent(
                    prompt_input,
                    mode=None if chosen_mode == "auto" else chosen_mode,
                    llm_provider=selected_llm_key if use_llm_flag else None,
                    llm_api_key=api_key_val,
                    llm_endpoint=custom_endpoint,
                    llm_model=custom_model_name,
                    use_llm=use_llm_flag,
                )
            except Exception as err:
                result = {
                    "intent": "error",
                    "final_answer": f"Ошибка при обработке запроса: {err}",
                    "disclaimer": "Справочно-образовательная система.",
                }

        assistant_msg = {
            "role": "assistant",
            "content": result.get("final_answer", ""),
            "intent": result.get("intent", "pathology_qa"),
            "images": result.get("retrieved_images", []),
            "citations": result.get("citations", []),
            "disclaimer": result.get("disclaimer", ""),
            "llm_used": result.get("llm_used"),
        }
        render_message(assistant_msg)
        st.session_state.messages.append(assistant_msg)
