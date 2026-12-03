"""Менеджер скиллов спецификации agentskills.io: scan, catalog (L1), read_skill (L2) и run_script."""
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[3] / "skills"
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)


@dataclass(frozen=True)
class SkillRecord:
    name: str
    description: str
    root_dir: Path
    skill_md: Path
    scripts: tuple[str, ...]
    frontmatter: dict[str, Any]


class SkillError(Exception):
    """Ошибка работы со скиллами или нарушения границы scripts/."""


class SkillManager:
    """Управляет скиллами: Level 1 (каталог), Level 2 (SKILL.md), запуск scripts/ своего скилла."""

    def __init__(self, skills_dir: Path | str | None = None):
        self.skills_dir = Path(skills_dir) if skills_dir is not None else DEFAULT_SKILLS_DIR
        self._skills: dict[str, SkillRecord] = {}
        self.scan()

    def scan(self) -> dict[str, SkillRecord]:
        """Сканирует директорию скиллов и индексирует валидные SKILL.md."""
        found: dict[str, SkillRecord] = {}
        if not self.skills_dir.exists():
            self._skills = {}
            return found

        for child in sorted(self.skills_dir.iterdir()):
            if not child.is_dir():
                continue
            skill_md = child / "SKILL.md"
            if not skill_md.is_file():
                continue
            raw = skill_md.read_text(encoding="utf-8")
            m = _FRONTMATTER_RE.match(raw)
            if not m:
                continue
            fm = yaml.safe_load(m.group(1)) or {}
            if not isinstance(fm, dict):
                continue
            name = str(fm.get("name", "")).strip()
            description = str(fm.get("description", "")).strip()
            if not name or not description:
                continue

            scripts_dir = child / "scripts"
            scripts: list[str] = []
            if scripts_dir.is_dir():
                for sc in sorted(scripts_dir.iterdir()):
                    if sc.is_file() and sc.suffix == ".py" and not sc.name.startswith("_"):
                        scripts.append(sc.name)

            found[name] = SkillRecord(
                name=name,
                description=description,
                root_dir=child.resolve(),
                skill_md=skill_md.resolve(),
                scripts=tuple(scripts),
                frontmatter=fm,
            )

        self._skills = found
        return dict(found)

    def catalog(self) -> list[dict[str, Any]]:
        """Уровень 1 (Progressive Disclosure): только name, description и список имён скриптов."""
        return [
            {
                "name": rec.name,
                "description": rec.description,
                "scripts": list(rec.scripts),
            }
            for rec in self._skills.values()
        ]

    def catalog_prompt_block(self) -> str:
        """Компактный XML-блок каталога скиллов (Level 1) для системного промпта."""
        items = self.catalog()
        if not items:
            return "<available_skills />"
        lines = ["<available_skills>"]
        for item in items:
            scripts_str = ", ".join(item["scripts"]) if item["scripts"] else "none"
            lines.append(
                f'  <skill name="{item["name"]}" scripts="{scripts_str}">\n'
                f'    {item["description"]}\n'
                f"  </skill>"
            )
        lines.append("</available_skills>")
        return "\n".join(lines)

    def read_skill(self, name: str) -> dict[str, Any]:
        """Уровень 2: читает полный SKILL.md запрошенного скилла."""
        rec = self._skills.get(name)
        if rec is None:
            raise SkillError(f"Скилл '{name}' не найден. Доступные: {sorted(self._skills)}")
        content = rec.skill_md.read_text(encoding="utf-8")
        return {
            "name": rec.name,
            "description": rec.description,
            "scripts": list(rec.scripts),
            "instructions": content,
        }

    def run_script(
        self,
        skill_name: str,
        script_name: str,
        arguments: str | dict[str, Any] = "{}",
        *,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Запускает скрипт ТОЛЬКО из директории scripts/ указанного скилла."""
        rec = self._skills.get(skill_name)
        if rec is None:
            raise SkillError(f"Скилл '{skill_name}' не найден.")

        if not script_name or "/" in script_name or "\\" in script_name or ".." in script_name:
            raise SkillError(
                f"Запрещённое имя скрипта '{script_name}': допускается только имя файла внутри {skill_name}/scripts/."
            )

        scripts_root = (rec.root_dir / "scripts").resolve()
        if not scripts_root.is_dir():
            raise SkillError(f"У скилла '{skill_name}' отсутствует директория scripts/.")

        target = (scripts_root / script_name).resolve()
        try:
            target.relative_to(scripts_root)
        except ValueError:
            raise SkillError(
                f"Нарушение изоляции: путь '{script_name}' выходит за пределы {skill_name}/scripts/."
            ) from None

        if not target.is_file():
            raise SkillError(f"Скрипт '{script_name}' не найден в {skill_name}/scripts/.")

        payload_str = json.dumps(arguments, ensure_ascii=False) if isinstance(arguments, dict) else str(arguments)

        proc = subprocess.run(
            [sys.executable, str(target), payload_str],
            cwd=str(rec.root_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        parsed: Any = stdout
        if stdout:
            try:
                parsed = json.loads(stdout)
            except json.JSONDecodeError:
                parsed = stdout

        return {
            "skill": skill_name,
            "script": script_name,
            "returncode": proc.returncode,
            "output": parsed,
            "stderr": stderr or None,
        }
