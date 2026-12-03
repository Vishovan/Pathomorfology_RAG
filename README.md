# Pathomorfology RAG

Справочно-образовательный ИИ-ассистент для патологоанатомов и студентов: отвечает на вопросы по патоморфологии со ссылками на источники, подбирает микропрепараты и консультирует по ГОСТам для медицинского ПО.

> ⚠️ Система **не является медицинским изделием** и не предназначена для постановки диагноза конкретным пациентам ([обоснование Non-SaMD](pathology-rag/docs/gost/Intended_Use_and_Regulatory_Limitations.md)).

## Возможности

- **Контур управления (Agent Harness)** — цикл с лимитом шагов (`max_steps`) и причиной остановки, реестр инструментов со схемами `additionalProperties: false`, права `allow / ask / deny` из `pathology-rag/configs/harness_permissions.yaml`, пауза на подтверждение человека (`ask`), хук маскирования ПДн (152-ФЗ) после чтения внешнего текста и трасса JSONL (просмотр и скачивание в интерфейсе).
- **Скиллы (`agentskills.io`)** — два профильных скилла с детерминированными скриптами в `scripts/` (`breast-cancer-ihc-grading` и `pathology-report-audit`), уровни раскрытия 1 и 2 (`scan`, `catalog`, `read_skill`, `run_script`), проходят `skills-ref validate`.
- **РМЖ и ИГХ** — HER2 (0 / 1+ / 2+ / 3+, HER2-low), FISH/SISH, Ki-67, ER/PR по Allred, Nottingham grade.
- **Общая патоморфология** — воспаление, некрозы, дистрофии, пневмонии, атеросклероз и др.
- **Атлас микропрепаратов** — фото с описанием, окраской, увеличением и ссылками на WSI.
- **Режим юриста** — ГОСТ 34.602, ГОСТ Р 56939 и др.; Роспатент / Минцифры / Росздравнадзор.
- **Научный поиск и MCP** — локальные калькуляторы (`stdio` / `SSE`) и внешний PubMed MCP.

Оркестрация и генерация работают через локальную **Ollama** (выбирается по умолчанию, если запущена на `localhost:11434`: `qwen2.5-coder:14b`, `t-tech/T-pro-it-2.1:q4_K_M`, `llama3.1:8b`), а также через облачные провайдеры (Groq, Gemini, OpenRouter, Free Cloud) или офлайн без LLM.

## Быстрый старт

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py      # http://localhost:8501
```

Ключи LLM — в `.streamlit/secrets.toml` (шаблон: [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)) или в переменных окружения. Без ключей доступны Free Cloud и автономный режим.

> Free Cloud отправляет вопрос публичному стороннему сервису — не используйте его с данными пациентов.

## Разработка

```bash
cd pathology-rag
pip install -e ".[ui,dev]"
ruff check . && pytest
```

Полный режим (векторный поиск Qdrant + загрузка своих PDF и сайтов): `pip install -e ".[index,ui]"`, `docker compose up -d`, затем `python scripts/ingest.py`.

## Структура

```
.
├── streamlit_app.py     # точка входа Streamlit Cloud -> pathology-rag/streamlit_app.py
├── requirements.txt     # зависимости облегчённого режима (Streamlit Cloud)
├── .streamlit/          # тема и шаблон secrets
├── .github/workflows/   # CI: ruff + pytest
├── scripts/             # запуск локальной LLM (Ollama / vLLM)
└── pathology-rag/       # приложение: агент LangGraph, поиск, база знаний, тесты, документация
```

## Документация

- [pathology-rag/docs/Pathomorfology_Harness_Report.pdf](pathology-rag/docs/Pathomorfology_Harness_Report.pdf) ([LaTeX-исходник](pathology-rag/docs/Pathomorfology_Harness_Report.tex)) — описание контура управления (Harness), политики прав, хуков ПДн, трасс JSONL и скиллов.
- [pathology-rag/README.md](pathology-rag/README.md) — подробное описание функций, архитектуры графа и скриптов.
- [pathology-rag/docs/gost/](pathology-rag/docs/gost/) — ТЗ по ГОСТ 34.602-2020, ведомость документов, описание архитектуры, регуляторный статус.

### Проверка скиллов и контура (Harness)

```bash
python -m skills_ref.cli validate pathology-rag/skills/breast-cancer-ihc-grading
python -m skills_ref.cli validate pathology-rag/skills/pathology-report-audit
cd pathology-rag && pytest -q
```

### Демонстрация MCP

В окружении Python 3.12 установите зависимости через `python -m pip install -r requirements.txt`.
Из корня репозитория запустите `./scripts/run_mcp_demo.sh` и откройте раздел
«Калькуляторы и источники». Команда запускает Streamlit и локальный SSE-сервер
на порту 8000. Для stdio приложение само создаёт дочерний процесс.
Для PubMed требуется доступ к https://pubmed.caseyjhand.com/mcp.
Конфигурация Cursor в `.cursor/mcp.json` предполагает Python с установленным SDK в PATH.

Для проверки без браузера из корня выполните
`python pathology-rag/scripts/check_mcp.py stdio`. При работающем SSE-сервере
повторите команду с аргументом `SSE`. Аргумент `PubMed` проверяет поиск
публикации по известному PMID через внешний сервер. Успешная проверка выводит
фактический обмен JSON-RPC. CI запускает обе локальные проверки.
