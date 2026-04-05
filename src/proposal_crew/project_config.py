"""
Load repo-root `config/project.yaml` (optional) + `config/project.example.yaml`,
then produce flat {{placeholder}} strings for `config/agents.yaml` and
`config/tasks.yaml`.

No personal data in repo: copy `config/project.example.yaml` → `config/project.yaml`
locally (gitignored).
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _load_yaml_path(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_project_dict(config_dir: Path) -> dict[str, Any]:
    example = config_dir / "project.example.yaml"
    local = config_dir / "project.yaml"
    if not example.is_file():
        raise FileNotFoundError(f"Missing {example}")
    merged = _load_yaml_path(example)
    if local.is_file():
        merged = _deep_merge(merged, _load_yaml_path(local))
    elif os.getenv("PROPOSAL_STRICT_PROJECT", "").lower() in ("1", "true", "yes"):
        raise FileNotFoundError(
            f"PROPOSAL_STRICT_PROJECT set but {local} not found. "
            "Copy project.example.yaml to project.yaml or unset the env var."
        )
    return merged


def _advisors_lines(advisors: list[Any]) -> tuple[str, str, str]:
    if not advisors:
        return "", "", ""
    parts: list[str] = []
    bullets: list[str] = []
    short: list[str] = []
    for a in advisors:
        if not isinstance(a, dict):
            continue
        name = str(a.get("name", "")).strip()
        area = str(a.get("area", a.get("expertise", ""))).strip()
        if name and area:
            parts.append(f"{name} ({area})")
            bullets.append(f"- {name} — {area}")
        elif name:
            parts.append(name)
            bullets.append(f"- {name}")
        lbl = str(a.get("short_name", name.split()[-1] if name else "")).strip()
        if lbl:
            short.append(lbl)
    return (
        "; ".join(parts),
        "\n".join(bullets),
        " / ".join(short) if short else "",
    )


def build_template_vars(config_dir: Path) -> dict[str, str]:
    raw = load_project_dict(config_dir)
    advisors = raw.get("advisors")
    if not isinstance(advisors, list):
        advisors = []
    adv_line, adv_bullets, adv_short = _advisors_lines(advisors)

    flat: dict[str, str] = {}
    skip = {"advisors"}
    for k, v in raw.items():
        if k in skip:
            continue
        if isinstance(v, (dict, list)):
            continue
        flat[k] = "" if v is None else str(v)

    flat["advisors_line"] = adv_line
    flat["advisors_bullets"] = adv_bullets
    flat["advisors_short"] = adv_short

    if os.getenv("PROPOSAL_PPTX_TEMPLATE", "").strip():
        flat["pptx_template_path"] = os.environ["PROPOSAL_PPTX_TEMPLATE"].strip()
    if os.getenv("PROPOSAL_PPTX_TEAM", "").strip():
        flat["pptx_team_line"] = os.environ["PROPOSAL_PPTX_TEAM"].strip()
    if os.getenv("PROPOSAL_PPTX_SUBTITLE", "").strip():
        flat["pptx_subtitle"] = os.environ["PROPOSAL_PPTX_SUBTITLE"].strip()
    return flat


def warn_if_unresolved_placeholders(obj: Any, label: str, *, max_report: int = 8) -> None:
    """Warn if any ``{{key}}`` remains after substitution (missing project.yaml keys)."""
    found: list[str] = []

    def walk(o: Any, path: str) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                p = f"{path}.{k}" if path else str(k)
                walk(v, p)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
        elif isinstance(o, str):
            for m in _PLACEHOLDER.finditer(o):
                found.append(f"{path}: {m.group(0)}")

    walk(obj, "")
    if not found:
        return
    tail = found[:max_report]
    extra = len(found) - len(tail)
    print(f"  [warn] Unfilled placeholders in {label} (edit config/project.yaml):")
    for line in tail:
        print(f"         • {line}")
    if extra > 0:
        print(f"         … and {extra} more")


def substitute_placeholders(obj: Any, vars_map: dict[str, str]) -> Any:
    if isinstance(obj, dict):
        return {k: substitute_placeholders(v, vars_map) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute_placeholders(v, vars_map) for v in obj]
    if isinstance(obj, str):

        def repl(m: re.Match[str]) -> str:
            key = m.group(1)
            if key in vars_map:
                return vars_map[key]
            return m.group(0)

        return _PLACEHOLDER.sub(repl, obj)
    return obj


def pptx_options_from_project(vars_map: dict[str, str]) -> dict[str, str | None]:
    tp = (vars_map.get("pptx_template_path") or "").strip()
    return {
        "team_names": vars_map.get("pptx_team_line")
        or vars_map.get("authors_slide_line"),
        "subtitle": vars_map.get("pptx_subtitle") or vars_map.get("affiliation_line"),
        "template_path": tp if tp else None,
    }
