"""Веб-приложение Pathology RAG: контур управления (Harness), поиск по базе, MCP и трассы JSONL."""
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
    from pathrag.retrieval.pubmed_query import PUBLICATION_TYPES
except ImportError as e:
    st.error(f"Ошибка импорта модулей Pathology RAG: {e}")
    st.stop()


def _img_stretch(src: Any, caption: str | None = None) -> None:
    try:
        st.image(src, caption=caption, width="stretch")
    except TypeError:
        st.image(src, caption=caption, use_container_width=True)


st.set_page_config(page_title="Pathology RAG", layout="wide", initial_sidebar_state="expanded")

# Минимум CSS: ширина контейнера, скрытие футера и аккуратная подсветка карточек источников
st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {max-width: 980px; padding-top: 2rem;}
    .cite {display: flex; gap: 10px; align-items: flex-start; padding: 10px 12px; margin-bottom: 8px;
           border: 1px solid #E2E8F0; border-left: 3px solid #0284C7; border-radius: 6px; background: #F8FAFC; font-size: 0.85rem;}
    .cite:last-child {margin-bottom: 0;}
    .cite-n {flex: none; min-width: 22px; height: 22px; border-radius: 4px; display: grid; place-items: center;
             background: #E0F2FE; color: #0369A1; font-size: 0.75rem; font-weight: 600;}
    .cite-src {color: #0F172A; font-weight: 600;}
    .cite-meta {color: #475569; font-size: 0.78rem; margin-top: 2px; line-height: 1.45;}
    .cite a {color: #0284C7; text-decoration: none; font-weight: 500;}
    .cite a:hover {text-decoration: underline;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Боковая панель
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Pathology RAG")
    section = st.radio(
        "Раздел",
        ["Контур (Harness)", "Справочный поиск", "Калькуляторы (MCP)", "Трассы и скиллы"],
        key="workspace_section",
        label_visibility="collapsed",
    )
    st.divider()

    st.caption("Языковая модель")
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
        custom_endpoint = st.text_input("Адрес Ollama", value="http://localhost:11434/v1")
        model_choices = _ollama_models or ["qwen2.5-coder:14b", "llama3.1:8b", "t-tech/T-pro-it-2.1:q4_K_M", "qwen2.5-coder:32b"]
        custom_model_name = st.selectbox("Модель", model_choices)
        if not _local_ollama_available:
            st.warning("Ollama недоступна на localhost:11434")
    elif selected_llm_key == "groq":
        api_key_val = st.text_input("API-ключ Groq", value=groq_secret, type="password")
        custom_model_name = st.selectbox("Модель", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen-2.5-32b"])
    elif selected_llm_key == "gemini":
        api_key_val = st.text_input("API-ключ Gemini", value=gemini_secret, type="password")
        custom_model_name = st.selectbox("Модель", ["gemini-2.0-flash", "gemini-2.5-flash"])
    elif selected_llm_key == "openrouter":
        api_key_val = st.text_input("API-ключ OpenRouter", value=openrouter_secret, type="password")
        custom_model_name = st.selectbox(
            "Модель",
            ["meta-llama/llama-3.3-70b-instruct:free", "qwen/qwen-2.5-72b-instruct:free", "google/gemini-2.0-flash-exp:free"],
        )

    if selected_llm_key != "autonomous":
        if st.button("Проверить подключение", use_container_width=True):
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
        st.caption("Область поиска")
        mode_options = {
            "auto": "Автоматически",
            "breast_cancer": "ИГХ молочной железы",
            "pathology": "Общая патоморфология",
            "images": "Микропрепараты (WSI)",
            "legal": "Стандарты ГОСТ",
            "literature": "PubMed / arXiv",
            "pubmed_agent": "PubMed · агентный поиск",
        }
        chosen_mode = st.radio(
            "Область",
            options=list(mode_options.keys()),
            format_func=lambda k: mode_options[k],
            label_visibility="collapsed",
        )
    else:
        chosen_mode = "auto"

    pubmed_filters = {}
    if chosen_mode in {"literature", "pubmed_agent"}:
        pubmed_filters = {
            key: value for key, value in {
                "date_from": st.text_input("Опубликовано с", placeholder="ГГГГ-ММ-ДД").strip(),
                "date_to": st.text_input("Опубликовано по", placeholder="ГГГГ-ММ-ДД").strip(),
                "publication_type": st.selectbox("Тип публикации PubMed", PUBLICATION_TYPES, index=None),
            }.items() if value
        }

    st.divider()
    st.caption("Справочно-образовательная система (Non-SaMD). Не является медицинским изделием.")


# -----------------------------------------------------------------------------
# Маршрутизация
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
# Раздел: Справочный поиск (RAG)
# -----------------------------------------------------------------------------
st.title("Справочный поиск")
st.caption("Протоколы ИГХ РМЖ (HER2, Ki-67, Allred), микропрепараты WSI и нормативная база ГОСТ.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    if st.button("HER2 2+ и FISH", use_container_width=True):
        st.session_state["active_preset"] = "Какие критерии оценки HER2 2+ при раке молочной железы и когда требуется подтверждающее тестирование FISH?"
with c2:
    if st.button("Ki-67 (Люминальные типы)", use_container_width=True):
        st.session_state["active_preset"] = "Как подсчитывается Ki-67 и какие пороговые значения разделяют люминальный А и В подтипы?"
with c3:
    if st.button("Препарат: пневмония", use_container_width=True):
        st.session_state["active_preset"] = "Покажи микропрепарат серого опеченения при крупозной пневмонии"
with c4:
    if st.button("ГОСТ и Non-SaMD", use_container_width=True):
        st.session_state["active_preset"] = "Какие процедуры пройти (Роспатент, Минцифры, Росздравнадзор) и какие ГОСТы нужны для разработки ТЗ?"


def resolve_img_source(img_dict: dict) -> str | None:
    loc = img_dict.get("local_path")
    if loc and (CURRENT_DIR / loc).exists():
        return str(CURRENT_DIR / loc)
    return img_dict.get("image_url")


def render_citations(citations: list[dict]) -> None:
    def _esc(value: Any) -> str:
        return html.escape(str(value or ""))

    rows = []
    for i, c in enumerate(citations, 1):
        ref = str(c.get("reference") or "")
        url_m = re.search(r"https?://\S+", ref)
        url = str(c.get("url") or (url_m.group(0) if url_m else "")).strip()
        url = _esc(url) if re.fullmatch(r"https?://[^\s<>]+", url, re.I) else ""
        meta = _esc(re.sub(r"https?://\S+", "", ref).strip(" ·"))
        identifiers = "".join(f" · {label} {_esc(c[key])}" for key, label in (("doi", "DOI"), ("pmid", "PMID")) if c.get(key))
        link = f' · <a href="{url}" target="_blank" rel="noopener noreferrer">открыть ↗</a>' if url else ""
        snippet = f'<div class="cite-meta">{_esc(c["snippet"])}</div>' if c.get("snippet") else ""
        rows.append(
            f'<div class="cite"><span class="cite-n">{i}</span><div>'
            f'<div class="cite-src">{_esc(c.get("source"))}</div>'
            f'<div class="cite-meta">{_esc(c.get("title"))}{" · " + meta if meta else ""}{identifiers}{link}</div>'
            f'{snippet}'
            f'</div></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_images(images: list[dict]) -> None:
    if not images:
        return
    cols = st.columns(min(len(images), 2))
    for i, img in enumerate(images[:4]):
        with cols[i % 2]:
            with st.container(border=True):
                caption = img.get("title", "Микропрепарат")
                src = resolve_img_source(img)
                if src:
                    try:
                        _img_stretch(src, caption=caption)
                    except Exception:
                        if img.get("image_url") and img.get("image_url") != src:
                            _img_stretch(img["image_url"], caption=caption)
                st.caption(f"{img.get('organ', '-')} · {img.get('stain', 'H&E')} · {img.get('magnification', '-')}")
                if img.get("caption"):
                    st.write(img["caption"])
                wsi = img.get("wsi_url") or img.get("image_url")
                if wsi and re.match(r"^https?://", str(wsi), re.IGNORECASE):
                    st.link_button("Открыть WSI", str(wsi))


def render_message(msg: dict) -> None:
    if msg["role"] == "assistant" and msg.get("intent") and msg["intent"] != "system_welcome":
        meta = [f"маршрут: `{msg['intent']}`"]
        if msg.get("llm_used"):
            meta.append(f"модель: `{msg['llm_used']}`")
        st.caption(" · ".join(meta))

    st.markdown(msg["content"])
    render_images(msg.get("images") or [])

    citations = msg.get("citations") or []
    if citations:
        with st.expander(f"Источники ({len(citations)})", expanded=True):
            render_citations(citations)

    if msg.get("disclaimer"):
        st.caption(msg["disclaimer"])


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Введите вопрос по патоморфологии, ИГХ РМЖ, микропрепаратам WSI или стандартам ГОСТ.",
            "intent": "system_welcome",
            "images": [],
            "citations": [],
            "disclaimer": "Справочно-образовательная система (Non-SaMD).",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        render_message(msg)

prompt_input = st.chat_input("Введите запрос...")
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
                    pubmed_filters=pubmed_filters,
                )
            except Exception as err:
                result = {
                    "intent": "error",
                    "final_answer": f"Ошибка: {err}",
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
