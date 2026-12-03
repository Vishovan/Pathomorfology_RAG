"""Загрузка и проверка прав доступа инструментов (allow / ask / deny) из YAML-файла."""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

Permission = Literal["allow", "ask", "deny"]
VALID_PERMISSIONS = frozenset({"allow", "ask", "deny"})

DEFAULT_PERMISSIONS_PATH = Path(__file__).resolve().parents[3] / "configs" / "harness_permissions.yaml"


@dataclass(frozen=True)
class PermissionPolicy:
    """Матрица прав инструментов, загруженная из файла."""

    tools: dict[str, Permission]
    default: Permission = "deny"
    source_path: Path | None = None

    def check(self, tool_name: str) -> Permission:
        return self.tools.get(tool_name, self.default)

    def as_dict(self) -> dict[str, str]:
        return dict(self.tools)


def load_permissions(path: Path | str | None = None) -> PermissionPolicy:
    """Читает YAML-файл с правами allow / ask / deny."""
    file_path = Path(path) if path is not None else DEFAULT_PERMISSIONS_PATH
    if not file_path.exists():
        raise FileNotFoundError(f"Файл прав доступа не найден: {file_path}")
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Файл прав должен содержать YAML-словарь.")

    default = str(raw.get("default", "deny")).strip().lower()
    if default not in VALID_PERMISSIONS:
        raise ValueError(f"Недопустимое значение default='{default}'. Ожидается allow, ask или deny.")

    raw_tools = raw.get("tools") or {}
    if not isinstance(raw_tools, dict):
        raise ValueError("Секция 'tools' должна быть словарём.")

    parsed: dict[str, Permission] = {}
    for name, perm in raw_tools.items():
        val = str(perm).strip().lower()
        if val not in VALID_PERMISSIONS:
            raise ValueError(f"Недопустимое право '{val}' для инструмента '{name}'.")
        parsed[str(name)] = val  # type: ignore[assignment]

    return PermissionPolicy(tools=parsed, default=default, source_path=file_path)  # type: ignore[arg-type]
