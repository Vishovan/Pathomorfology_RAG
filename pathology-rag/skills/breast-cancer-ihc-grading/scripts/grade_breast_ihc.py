#!/usr/bin/env python3
"""Детерминированный расчёт Nottingham Grade, Allred ER/PR, Ki-67, HER2 и подтипа РМЖ."""
import json
import sys
from typing import Any


def _calc_nottingham(data: dict[str, Any], errors: list[str]) -> dict[str, Any] | None:
    keys = ("tubules", "nuclei", "mitoses")
    if not any(k in data and data[k] is not None for k in keys):
        return None
    if not all(k in data and data[k] is not None for k in keys):
        errors.append("Для Ноттингемской шкалы нужны все 3 параметра: tubules, nuclei, mitoses (1..3).")
        return None
    vals: dict[str, int] = {}
    for k in keys:
        try:
            v = int(data[k])
        except (TypeError, ValueError):
            errors.append(f"Параметр {k} должен быть целым числом от 1 до 3.")
            return None
        if v not in (1, 2, 3):
            errors.append(f"Параметр {k}={v} вне диапазона 1..3.")
            return None
        vals[k] = v
    score = sum(vals.values())
    grade = 1 if score <= 5 else (2 if score <= 7 else 3)
    return {
        "score": score,
        "grade": f"G{grade}",
        "components": vals,
        "reference": "Elston & Ellis (1991), doi:10.1111/j.1365-2559.1991.tb00229.x",
    }


def _calc_allred(prefix: str, data: dict[str, Any], errors: list[str]) -> dict[str, Any] | None:
    p_key, i_key, pct_key = f"{prefix}_proportion", f"{prefix}_intensity", f"{prefix}_percent"
    if p_key in data and data[p_key] is not None and i_key in data and data[i_key] is not None:
        try:
            prop = int(data[p_key])
            inten = int(data[i_key])
        except (TypeError, ValueError):
            errors.append(f"Параметры {p_key} и {i_key} должны быть целыми числами.")
            return None
        if not (0 <= prop <= 5 and 0 <= inten <= 3):
            errors.append(f"Allred {prefix.upper()}: proportion 0..5, intensity 0..3.")
            return None
        if (prop == 0) != (inten == 0):
            errors.append(f"Allred {prefix.upper()}: при отсутствии окрашивания оба значения должны быть 0.")
            return None
        total = prop + inten
        positive = total >= 3
        return {"allred_score": total, "status": "positive" if positive else "negative", "positive": positive}

    if pct_key in data and data[pct_key] is not None:
        try:
            pct = float(data[pct_key])
        except (TypeError, ValueError):
            errors.append(f"Параметр {pct_key} должен быть числом от 0 до 100.")
            return None
        if not (0.0 <= pct <= 100.0):
            errors.append(f"Параметр {pct_key}={pct} вне диапазона 0..100.")
            return None
        if pct < 1.0:
            status = "negative"
        elif pct < 10.0:
            status = "low-positive (1–9%)"
        else:
            status = "positive"
        return {"percent": round(pct, 1), "status": status, "positive": pct >= 1.0}
    return None


def _calc_ki67(data: dict[str, Any], errors: list[str]) -> dict[str, Any] | None:
    if "ki67_percent" not in data or data["ki67_percent"] is None:
        return None
    try:
        pct = float(data["ki67_percent"])
    except (TypeError, ValueError):
        errors.append("Параметр ki67_percent должен быть числом от 0 до 100.")
        return None
    if not (0.0 <= pct <= 100.0):
        errors.append(f"Параметр ki67_percent={pct} вне диапазона 0..100.")
        return None
    if pct < 14.0:
        cat = "low (<14%)"
    elif pct <= 20.0:
        cat = "borderline (14–20%)"
    else:
        cat = "high (>20%)"
    return {"percent": round(pct, 1), "category": cat, "high": pct >= 20.0}


def _calc_her2(data: dict[str, Any], errors: list[str]) -> dict[str, Any] | None:
    raw = data.get("her2_ihc")
    if raw is None:
        return None
    ihc = str(raw).strip()
    if ihc not in ("0", "1+", "2+", "3+"):
        errors.append(f"Параметр her2_ihc='{ihc}' должен быть одним из: 0, 1+, 2+, 3+.")
        return None
    fish = str(data.get("her2_fish") or "not_done").strip().lower()
    if fish not in ("positive", "negative", "not_done"):
        errors.append("Параметр her2_fish должен быть positive, negative или not_done.")
        return None

    if ihc == "3+":
        return {"ihc": ihc, "status": "HER2-positive", "positive": True, "fish_required": False}
    if ihc == "2+":
        if fish == "positive":
            return {"ihc": ihc, "fish": fish, "status": "HER2-positive (FISH+)", "positive": True, "fish_required": False}
        if fish == "negative":
            return {"ihc": ihc, "fish": fish, "status": "HER2-low (IHC 2+ / FISH-)", "positive": False, "fish_required": False}
        return {
            "ihc": ihc,
            "fish": "not_done",
            "status": "HER2 equivocal (2+) — требуется рефлекс-тестирование FISH/SISH",
            "positive": None,
            "fish_required": True,
        }
    if ihc == "1+":
        return {"ihc": ihc, "status": "HER2-negative (HER2-low, IHC 1+)", "positive": False, "fish_required": False}
    return {"ihc": ihc, "status": "HER2-negative (IHC 0)", "positive": False, "fish_required": False}


def _determine_subtype(er, pr, ki67, her2) -> str | None:
    if er is None and pr is None and her2 is None:
        return None
    hr_pos = bool((er and er.get("positive")) or (pr and pr.get("positive")))
    her2_pos = her2.get("positive") if her2 else None

    if her2_pos is None and her2 is not None:
        return "Не определён до результатов FISH/SISH (HER2 2+ equivocal)"
    if hr_pos:
        if her2_pos is True:
            return "Luminal B-like (HER2-positive)"
        pr_low = pr is not None and pr.get("percent") is not None and pr["percent"] < 20.0
        ki_high = bool(ki67 and ki67.get("high"))
        if ki_high or pr_low:
            return "Luminal B-like (HER2-negative)"
        if ki67 is not None:
            return "Luminal A-like"
        return "Luminal (требуется Ki-67 для разделения A/B)"
    if her2_pos is True:
        return "HER2-enriched (non-luminal)"
    if er is not None and pr is not None and her2_pos is False:
        return "Triple-negative breast cancer (TNBC)"
    return None


def main() -> None:
    raw = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        print(json.dumps({"ok": False, "validation_errors": [f"Некорректный JSON: {exc}"]}, ensure_ascii=False))
        return

    if not isinstance(data, dict):
        print(json.dumps({"ok": False, "validation_errors": ["Ожидается JSON-объект с параметрами."]}, ensure_ascii=False))
        return

    errors: list[str] = []
    nottingham = _calc_nottingham(data, errors)
    er = _calc_allred("er", data, errors)
    pr = _calc_allred("pr", data, errors)
    ki67 = _calc_ki67(data, errors)
    her2 = _calc_her2(data, errors)

    if errors:
        print(json.dumps({"ok": False, "validation_errors": errors}, ensure_ascii=False, indent=2))
        return

    result = {
        "ok": True,
        "nottingham": nottingham,
        "er": er,
        "pr": pr,
        "ki67": ki67,
        "her2": her2,
        "surrogate_subtype": _determine_subtype(er, pr, ki67, her2),
        "standards": [
            "ASCO/CAP HER2 Testing Guideline Update (2023)",
            "St. Gallen International Consensus Guidelines",
            "RUSSCO Практические рекомендации по лечению РМЖ",
        ],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
