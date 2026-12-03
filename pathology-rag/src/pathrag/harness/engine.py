"""Ядро Agent Harness: цикл с лимитом шагов, правами allow/ask/deny, хуками ПДн и трассой JSONL."""
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hooks import post_external_read_hook, redact_pii
from .llm_orchestrator import LLMResponse, ToolCallRequest, chat_with_tools
from .permissions import PermissionPolicy, load_permissions
from .registry import ToolRegistry, ToolSchemaError, UnknownToolError, build_default_registry
from .skills import SkillError, SkillManager
from .trace import TraceLogger

LLMCallable = Callable[[list[dict[str, Any]], list[dict[str, Any]]], LLMResponse]

HARNESS_SYSTEM_TEMPLATE = """Ты — клинический и регуляторный AI-ассистент Pathomorfology RAG, работающий внутри Agent Harness.

Правила работы:
1. Используй только зарегистрированные инструменты и передавай строго описанные аргументы.
2. Перед применением любого скилла из каталога <available_skills> СНАЧАЛА вызови `read_skill(name=...)` (уровень 2), затем строго следуй его шагам и разделу «Нельзя».
3. Детерминированные расчёты и аудит выполняй ТОЛЬКО через `run_script` (или калькуляторы) — никогда не считай формулы и не пересказывай код скрипта вручную.
4. Как только ты получил успешный JSON-результат от `run_script` (`"ok": true`) или от поискового инструмента и данных достаточно — НЕ вызывай инструменты повторно, а сразу сформируй развёрнутый, чёткий, клинически грамотный итоговый ответ на русском языке (с разделами, показателями, рекомендациями и ссылками на стандарты из результата).
5. Никогда не включай персональные данные пациента (ФИО, СНИЛС, ОМС, телефон, email, дату рождения) в ответы и внешние запросы.
6. Всегда завершай ответ кратким уведомлением о справочно-образовательном характере системы (Non-SaMD).

Каталог доступных скиллов (Уровень 1):
{skills_catalog}
"""


@dataclass
class PendingApproval:
    step: int
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]


@dataclass
class HarnessState:
    run_id: str
    trace_path: Path
    messages: list[dict[str, Any]]
    step: int = 0
    max_steps: int = 8
    stop_reason: str | None = None
    final_answer: str | None = None
    provider_label: str = ""
    pending_approval: PendingApproval | None = None
    trace_records: list[dict[str, Any]] = field(default_factory=list)


class AgentHarness:
    """Агентный харнесс с лимитом шагов, allow/ask/deny, хуками ПДн, скиллами и трассой JSONL."""

    def __init__(
        self,
        *,
        registry: ToolRegistry | None = None,
        policy: PermissionPolicy | None = None,
        skill_manager: SkillManager | None = None,
        traces_dir: Path | str | None = None,
        max_steps: int = 8,
        llm_fn: LLMCallable | None = None,
        provider: str = "groq",
        api_key: str | None = None,
        endpoint_url: str | None = None,
        model_name: str | None = None,
    ):
        self.skill_manager = skill_manager or SkillManager()
        self.registry = registry or build_default_registry(self.skill_manager)
        self.policy = policy or load_permissions()
        self.traces_dir = traces_dir
        self.max_steps = max(1, int(max_steps))
        self.provider = provider
        self.api_key = api_key
        self.endpoint_url = endpoint_url
        self.model_name = model_name
        self._llm_fn = llm_fn or self._default_llm_call

    def _default_llm_call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        return chat_with_tools(
            messages,
            tools,
            provider=self.provider,
            api_key=self.api_key,
            endpoint_url=self.endpoint_url,
            model_name=self.model_name,
        )

    def _system_prompt(self) -> str:
        return HARNESS_SYSTEM_TEMPLATE.format(skills_catalog=self.skill_manager.catalog_prompt_block())

    def start(self, user_query: str) -> HarnessState:
        """Запускает новый цикл харнесса для запроса пользователя."""
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        logger = TraceLogger(run_id, traces_dir=self.traces_dir)
        state = HarnessState(
            run_id=run_id,
            trace_path=logger.path,
            messages=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": user_query},
            ],
            max_steps=self.max_steps,
        )
        return self._run_loop(state, logger)

    def resume(self, state: HarnessState, *, approved: bool) -> HarnessState:
        """Продолжает остановленный цикл после решения человека (ask -> Approve / Reject)."""
        if state.pending_approval is None:
            return state

        logger = TraceLogger(state.run_id, traces_dir=state.trace_path.parent)
        pending = state.pending_approval
        state.pending_approval = None
        state.stop_reason = None

        if not approved:
            denial_payload = {
                "error": f"Пользователь отклонил выполнение инструмента '{pending.tool_name}'.",
                "approved": False,
            }
            rec = logger.log_turn(
                step=pending.step,
                tool=pending.tool_name,
                arguments=pending.arguments,
                result=denial_payload,
                decision="rejected_by_user",
                stop_reason=None,
            )
            state.trace_records.append(rec)
            state.messages.append({
                "role": "tool",
                "tool_call_id": pending.tool_call_id,
                "name": pending.tool_name,
                "content": json.dumps(denial_payload, ensure_ascii=False),
            })
            return self._run_loop(state, logger)

        self._execute_and_record(
            state=state,
            logger=logger,
            step=pending.step,
            tc=ToolCallRequest(id=pending.tool_call_id, name=pending.tool_name, arguments=pending.arguments),
            decision="approved_by_user",
        )
        return self._run_loop(state, logger)

    def _execute_and_record(
        self,
        *,
        state: HarnessState,
        logger: TraceLogger,
        step: int,
        tc: ToolCallRequest,
        decision: str,
    ) -> None:
        try:
            raw_result = self.registry.execute(tc.name, tc.arguments)
            sanitized, hook_report = post_external_read_hook(tc.name, raw_result)
            hook_dict = hook_report.to_dict()
            result_payload = sanitized
        except (SkillError, ValueError, RuntimeError, Exception) as exc:
            result_payload = {"error": str(exc)}
            hook_dict = None

        rec = logger.log_turn(
            step=step,
            tool=tc.name,
            arguments=tc.arguments,
            result=result_payload,
            decision=decision,
            hook=hook_dict,
            stop_reason=None,
        )
        state.trace_records.append(rec)
        state.messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "name": tc.name,
            "content": json.dumps(result_payload, ensure_ascii=False),
        })

    def _run_loop(self, state: HarnessState, logger: TraceLogger) -> HarnessState:
        openai_tools = self.registry.openai_tools()

        while state.step < state.max_steps:
            state.step += 1
            response = self._llm_fn(state.messages, openai_tools)
            if response.provider_label:
                state.provider_label = response.provider_label

            if response.error:
                state.stop_reason = "llm_error"
                state.final_answer = f"Ошибка оркестратора LLM: {response.error}"
                rec = logger.log_turn(
                    step=state.step,
                    tool=None,
                    arguments={},
                    result={"error": response.error},
                    decision="error",
                    stop_reason=state.stop_reason,
                )
                state.trace_records.append(rec)
                return state

            if not response.tool_calls:
                safe_answer, _ = redact_pii(response.content or "")
                state.final_answer = str(safe_answer)
                state.stop_reason = "completed"
                state.messages.append({"role": "assistant", "content": state.final_answer})
                rec = logger.log_turn(
                    step=state.step,
                    tool=None,
                    arguments={},
                    result={"final_answer": state.final_answer},
                    decision="finish",
                    stop_reason=state.stop_reason,
                )
                state.trace_records.append(rec)
                return state

            # Берём первый вызов на оборот, чтобы ровно одна строка JSONL соответствовала одному обороту
            tc = response.tool_calls[0]
            state.messages.append({
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                    }
                ],
            })

            # 1. Проверка существования инструмента и JSON Schema (additionalProperties: false)
            try:
                self.registry.validate(tc.name, tc.arguments)
            except UnknownToolError as exc:
                err_payload = {"error": str(exc)}
                rec = logger.log_turn(
                    step=state.step,
                    tool=tc.name,
                    arguments=tc.arguments,
                    result=err_payload,
                    decision="unknown_tool_rejected",
                    stop_reason=None,
                )
                state.trace_records.append(rec)
                state.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(err_payload, ensure_ascii=False),
                })
                continue
            except ToolSchemaError as exc:
                err_payload = {"error": str(exc)}
                rec = logger.log_turn(
                    step=state.step,
                    tool=tc.name,
                    arguments=tc.arguments,
                    result=err_payload,
                    decision="schema_rejected",
                    stop_reason=None,
                )
                state.trace_records.append(rec)
                state.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(err_payload, ensure_ascii=False),
                })
                continue

            # 2. Проверка прав доступа из файла (allow / ask / deny)
            perm = self.policy.check(tc.name)
            if perm == "deny":
                deny_payload = {"error": f"Инструмент '{tc.name}' запрещён политикой безопасности (deny)."}
                rec = logger.log_turn(
                    step=state.step,
                    tool=tc.name,
                    arguments=tc.arguments,
                    result=deny_payload,
                    decision="deny",
                    stop_reason=None,
                )
                state.trace_records.append(rec)
                state.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(deny_payload, ensure_ascii=False),
                })
                continue

            if perm == "ask":
                state.stop_reason = "awaiting_approval"
                state.pending_approval = PendingApproval(
                    step=state.step,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                )
                rec = logger.log_turn(
                    step=state.step,
                    tool=tc.name,
                    arguments=tc.arguments,
                    result={"status": "paused_for_human_approval"},
                    decision="ask",
                    stop_reason=state.stop_reason,
                )
                state.trace_records.append(rec)
                return state

            # 3. Выполнение (allow) + post-read PII hook + запись в трассу JSONL
            self._execute_and_record(
                state=state,
                logger=logger,
                step=state.step,
                tc=tc,
                decision="allow",
            )

        state.stop_reason = "max_steps_reached"
        state.final_answer = (
            f"Цикл остановлен: достигнут лимит шагов ({state.max_steps}). "
            "Проверьте трассу JSONL для подробностей."
        )
        rec = logger.log_turn(
            step=state.step,
            tool=None,
            arguments={},
            result={"warning": state.final_answer},
            decision="limit",
            stop_reason=state.stop_reason,
        )
        state.trace_records.append(rec)
        return state
