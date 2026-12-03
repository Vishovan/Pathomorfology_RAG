"""Run the two educational skills from the chat and return a trace for each turn."""

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

from .mcp_calculators.client import invoke

SKILLS_DIR = Path(__file__).resolve().parents[3] / "skills"
KI67 = "ki67-calculation"
LOOKUP = "reference-row-lookup"
ROUTES = {
    KI67: ("validate_counts.py", "ki67", ("positive", "total")),
    LOOKUP: ("validate_code.py", "lookup_reference_row", ("code",)),
}

_KI67 = r"(?<!\w)ki[\s\-‐‑–—]*67(?!\w)"
_CALCULATE = r"(?:рассчитай\w*|посчитай\w*|вычисли\w*|calculate|compute)"
_COUNT_PAIR = re.compile(
    r"(?<![\w.,])[+-]?\d+(?:[.,]\d+)?"
    r"\s*(?:положительн\w*\s*(?:клет\w*\s*)?)?"
    r"(?:из\s+|/\s*)"
    r"[+-]?\d+(?:[.,]\d+)?(?!\w)",
    re.IGNORECASE,
)
_LOOKUP = re.compile(
    r"^\s*(?:(?:найди\w*|покажи\w*|find|show)\s+(?:строк\w*|запис\w*|row)"
    r"(?:\s+(?:по коду\s+)?`?[\w-]+`?)?[.!?]?\s*$"
    r"|(?:(?:найди\w*|покажи\w*)\s+)?(?:код\w*\s+)?ihc-)",
    re.IGNORECASE,
)


def scan() -> list[Path]:
    """Discover published skills without opening arbitrary paths."""
    return sorted(SKILLS_DIR.glob("*/SKILL.md"))


def catalog(paths: list[Path]) -> dict[str, dict[str, str]]:
    """Read the skill names and descriptions for routing and display."""
    entries = {}
    for path in paths:
        name = path.parent.name
        if name not in ROUTES:
            continue
        _, metadata, _ = _skill_sections(path)
        fields = yaml.safe_load(metadata)
        if not isinstance(fields, dict) or fields.get("name") != name:
            raise ValueError(f"Некорректное имя скилла: {name}.")
        description = fields.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"У скилла {name} отсутствует описание.")
        entries[name] = {"name": name, "description": description}
    return entries


def _skill_sections(path: Path) -> list[str]:
    path = path.resolve()
    if not path.is_relative_to(SKILLS_DIR.resolve()):
        raise ValueError("Файл инструкции находится за пределами каталога скиллов.")
    sections = re.split(r"^---\s*$", path.read_text(encoding="utf-8-sig"), maxsplit=2, flags=re.MULTILINE)
    if len(sections) != 3 or sections[0].strip():
        raise ValueError(f"У скилла {path.parent.name} отсутствует блок метаданных.")
    return sections


def read_skill(name: str) -> str:
    """Load the selected skill's instructions at the second level."""
    if name not in ROUTES:
        raise ValueError("Неизвестный скилл.")
    _, _, body = _skill_sections(SKILLS_DIR / name / "SKILL.md")
    if not body.strip():
        raise ValueError("Инструкция скилла пуста.")
    return body.strip()


def run_script(name: str, values: list[str]) -> dict:
    """Only invoke the fixed Python script in the selected skill's scripts directory."""
    script, _, keys = ROUTES[name]
    path = SKILLS_DIR / name / "scripts" / script
    if path.resolve() != SKILLS_DIR.resolve() / name / "scripts" / script:
        raise ValueError("Скрипт расположен за пределами разрешённой папки.")
    result = subprocess.run(
        [sys.executable, str(path), *values],
        capture_output=True,
        encoding="utf-8",
        timeout=5,
        check=False,
    )
    if result.returncode:
        if name == KI67:
            raise ValueError("Используйте целые числа: всего больше нуля, положительных от 0 до общего числа.")
        raise ValueError("Введите код в формате IHC-001.")
    data = json.loads(result.stdout)
    if not isinstance(data, dict) or set(data) != set(keys):
        raise ValueError("Скрипт вернул неожиданные аргументы.")
    return data


def _extract(prompt: str, name: str) -> list[str]:
    if name == KI67:
        question = re.sub(_KI67, "", prompt, flags=re.IGNORECASE)
        pairs = list(_COUNT_PAIR.finditer(question))
        if len(pairs) == 1:
            pair = pairs[0]
            if not re.search(r"\d", question[:pair.start()] + question[pair.end():]):
                return re.findall(r"[+-]?\d+(?:[.,]\d+)?", pair[0])
        raise ValueError("Укажите положительные и общее число клеток, например «120 из 500».")
    codes = re.findall(r"(?<![\w-])IHC-[\w-]+", prompt, flags=re.IGNORECASE)
    if len(codes) != 1:
        raise ValueError("Укажите один код строки в формате IHC-001.")
    return codes


def _answer(tool: str, result: dict) -> tuple[str, dict]:
    data = result.get("structuredContent")
    if data is None:
        data = json.loads(result["content"][0]["text"])
    if tool == "ki67":
        percent = data["percent"]
        if type(percent) not in (int, float) or not 0 <= percent <= 100:
            raise ValueError("Некорректный результат MCP.")
        return f"**Ki-67: {percent:g}%** на введённых числах.", {"percent": percent}
    if not data["found"]:
        return f"Строка `{data['code']}` в учебной таблице не найдена.", data
    row = data["row"]
    return f"**{row['code']}** · {row['name']}\n\n{row['description']}", data


def try_skill(prompt: str) -> dict | None:
    """Handle a recognized skill request. Return None to use the normal RAG route."""
    name = None
    if re.search(_KI67, prompt, re.IGNORECASE) and re.search(_CALCULATE, prompt, re.IGNORECASE):
        name = KI67
    elif _LOOKUP.match(prompt):
        name = LOOKUP
    if name is None:
        return None

    trace: list[dict] = []

    def step(action, **details):
        trace.append({"step": len(trace) + 1, "action": action, **details})

    def stop(message):
        trace[-1]["stop_reason"] = message
        return {"intent": name, "final_answer": message, "skill_trace": trace}

    step("scan")
    paths = scan()
    trace[-1]["result"] = len(paths)
    step("catalog")
    try:
        entries = catalog(paths)
        trace[-1]["result"] = list(entries.values())
        if name not in entries:
            return stop("Скилл отсутствует в каталоге.")
        step("read_skill", skill=name)
        instruction = read_skill(name)
        trace[-1]["result"] = {"characters": len(instruction)}
        script, tool, _ = ROUTES[name]
        step("run_script", script=f"scripts/{script}")
        args = run_script(name, _extract(prompt, name))
        trace[-1]["result"] = args
    except (OSError, ValueError, yaml.YAMLError, subprocess.TimeoutExpired) as exc:
        return stop(str(exc))

    step("tools/call", tool=tool, arguments=args)
    try:
        reply, _, error = invoke("tools/call", {"name": tool, "arguments": args})
        if error:
            trace[-1]["error"] = error
            return stop("Вызов локального MCP завершился ошибкой. Откройте трассу.")
        answer, result = _answer(tool, reply)
        trace[-1]["result"] = result
    except (KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        trace[-1]["error"] = str(exc)
        return stop("Не удалось получить результат локального MCP. Откройте трассу.")

    return {"intent": name, "final_answer": answer, "skill_trace": trace}
