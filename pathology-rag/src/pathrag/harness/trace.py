"""Трассировка Agent Harness в формате JSONL (одна строка на оборот/шаг)."""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hooks import redact_pii

DEFAULT_TRACES_DIR = Path(__file__).resolve().parents[3] / "data" / "traces"


class TraceLogger:
    """Пишет JSONL-трассу с обязательной очисткой от ПДн перед записью."""

    def __init__(self, run_id: str, traces_dir: Path | str | None = None):
        self.run_id = run_id
        self.traces_dir = Path(traces_dir) if traces_dir is not None else DEFAULT_TRACES_DIR
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.traces_dir / f"{run_id}.jsonl"

    def log_turn(
        self,
        *,
        step: int,
        tool: str | None,
        arguments: dict[str, Any] | None,
        result: Any,
        stop_reason: str | None,
        decision: str = "allow",
        hook: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Записывает ровно одну строку JSON в файл трассы (с гарантированной очисткой ПДн)."""
        safe_args, args_pii = redact_pii(arguments or {})
        safe_result, res_pii = redact_pii(result)

        merged_pii = dict(args_pii)
        for k, v in res_pii.items():
            merged_pii[k] = merged_pii.get(k, 0) + v

        record: dict[str, Any] = {
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "tool": tool,
            "arguments": safe_args,
            "result": safe_result,
            "decision": decision,
            "hook": hook or {
                "hook": "trace_pii_guard",
                "triggered": True,
                "pii_redacted": bool(merged_pii),
                "redacted_categories": merged_pii,
            },
            "stop_reason": stop_reason,
        }
        if merged_pii and hook is not None:
            record["hook"] = {
                **hook,
                "pii_redacted": True,
                "trace_pii_redacted": merged_pii,
            }

        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def list_trace_files(traces_dir: Path | str | None = None) -> list[Path]:
    """Возвращает список JSONL-трасс (сначала новые)."""
    base = Path(traces_dir) if traces_dir is not None else DEFAULT_TRACES_DIR
    if not base.exists():
        return []
    return sorted(base.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)


def load_trace(path: Path | str) -> list[dict[str, Any]]:
    """Читает JSONL-трассу построчно."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows
