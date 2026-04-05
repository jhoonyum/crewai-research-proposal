"""
Auto-generate output/execution_report.md and execution_report.pptx
from JSON logs and output files.

Works generically: reads whatever logs exist, extracts agent names, task
names, statuses, and timestamps, and renders a structured report.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path


def _load_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError):
        return []


def _crew_label(filename: str) -> str:
    labels = {
        "crew1_log.json": "Crew 1 — Ideation & Context",
        "crew2_log.json": "Crew 2 — Drafting",
        "review_log.json": "Crew 3 — Review",
        "finalize_log.json": "Finalize",
    }
    return labels.get(filename, filename.replace("_log.json", "").title())


def _parse_proposal_title(out_dir: Path) -> str:
    fp = out_dir / "final_proposal.md"
    if not fp.exists():
        return "Research Proposal"
    for i, line in enumerate(fp.read_text(encoding="utf-8").split("\n")):
        stripped = line.strip().strip("*").strip("#").strip("*").strip()
        if re.match(r"^(\d+\.\s*)?title\s*$", stripped, re.IGNORECASE):
            for subsequent in fp.read_text(encoding="utf-8").split("\n")[i + 1:]:
                candidate = subsequent.strip().strip("*").strip("#").strip("*").strip()
                if candidate and len(candidate) > 10:
                    return candidate
    return "Research Proposal"


def _extract_verdict(out_dir: Path) -> str:
    rf = out_dir / "review_feedback.md"
    if not rf.exists():
        return "N/A"
    text = rf.read_text(encoding="utf-8")
    if "[Pass]" in text:
        return "**[Pass]**"
    if "[Revise]" in text:
        return "[Revise]"
    return "N/A"


def _count_references(out_dir: Path) -> int:
    fp = out_dir / "final_proposal.md"
    if not fp.exists():
        return 0
    text = fp.read_text(encoding="utf-8")
    refs = re.findall(r"^\d+\.\s+", text, re.MULTILINE)
    in_ref = False
    count = 0
    for line in text.split("\n"):
        if re.match(r"\*\*\d+\.\s*References\b", line, re.IGNORECASE):
            in_ref = True
            continue
        if in_ref and re.match(r"\*\*\d+\.", line):
            break
        if in_ref and re.match(r"^\d+\.\s+", line.strip()):
            count += 1
    return count


def _list_output_files(out_dir: Path) -> list[tuple[str, str]]:
    desc_map = {
        "final_proposal.md": "Complete research proposal",
        "presentation_slides.md": "Presentation outline (Markdown)",
        "presentation.pptx": "PowerPoint presentation",
        "ideation_briefs.md": "Research gap analyses & team profiles",
        "review_feedback.md": "Peer review with scores and verdict",
        "crew1_log.json": "Crew 1 execution log",
        "crew2_log.json": "Crew 2 execution log",
        "review_log.json": "Review crew execution log",
        "finalize_log.json": "Finalization crew execution log",
        "flow_checkpoint.json": "Flow state checkpoint",
        "execution_report.md": "This report",
        "execution_report.pptx": "Execution report presentation",
    }
    files = []
    for p in sorted(out_dir.iterdir()):
        if p.name.startswith((".", "~$")) or p.name == "agent_transcript_log.txt":
            continue
        if p.name.endswith(".potx"):
            continue
        desc = desc_map.get(p.name, "")
        files.append((p.name, desc))
    return files


def build_execution_report(
    out_dir: Path,
    template_vars: dict | None = None,
) -> Path:
    out_dir = Path(out_dir)
    tv = template_vars or {}

    title = _parse_proposal_title(out_dir)
    verdict = _extract_verdict(out_dir)
    ref_count = _count_references(out_dir)
    now = datetime.now().strftime("%B %d, %Y")

    team = tv.get("team_members_for_tasks", tv.get("pptx_team_line", ""))
    program = tv.get("course_program_name", "")
    institution = tv.get("institution_short_name", "")

    log_files = ["crew1_log.json", "crew2_log.json", "review_log.json", "finalize_log.json"]

    lines = [
        "# Execution Report",
        "",
        f"**Selected Topic:** {title}  ",
        f"**Team:** {team}  " if team else "",
        f"**Program:** {program}  " if program else "",
        f"**Execution Date:** {now}  ",
        f"**Final Verdict:** {verdict}",
        "",
        "---",
        "",
        "## Task Execution Summary",
        "",
    ]

    total_tasks = 0
    for lf in log_files:
        log = _load_log(out_dir / lf)
        if not log:
            continue

        label = _crew_label(lf)
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| Task | Agent | Status | Timestamp |")
        lines.append("|------|-------|--------|-----------|")

        for entry in log:
            task_name = entry.get("task_name") or "—"
            agent = entry.get("agent", "—")
            if len(agent) > 60:
                agent = agent[:57] + "..."
            status = entry.get("status", "—")
            ts = entry.get("timestamp", "—")
            lines.append(f"| {task_name} | {agent} | {status} | {ts} |")
            if status == "completed":
                total_tasks += 1

        lines.append("")

    lines.extend([
        "---",
        "",
        "## Deliverables",
        "",
        "| File | Description |",
        "|------|-------------|",
    ])
    for fname, desc in _list_output_files(out_dir):
        lines.append(f"| `{fname}` | {desc} |")

    lines.extend([
        "",
        "---",
        "",
        f"*{total_tasks} tasks completed. {ref_count} references cited in final proposal.*",
    ])

    report = "\n".join(lines)
    dest = out_dir / "execution_report.md"
    dest.write_text(report, encoding="utf-8")
    print(f"  Execution report saved: {dest}")

    try:
        build_report_pptx(out_dir, tv)
    except Exception as exc:
        print(f"  [Warning] Report PPTX: {exc}")

    return dest


# ── Report PPTX ─────────────────────────────────────────────

_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC = re.compile(r"\*(.+?)\*")
_MD_BACKTICK = re.compile(r"`([^`]+)`")


def _clean_md(text: str) -> str:
    text = _MD_BOLD.sub(r"\1", text)
    text = _MD_ITALIC.sub(r"\1", text)
    text = _MD_BACKTICK.sub(r"\1", text)
    return text.strip()


def _parse_report_sections(md_text: str) -> list[dict]:
    """Parse execution_report.md into slide-ready sections."""
    sections: list[dict] = []
    header_meta: list[str] = []
    current: dict | None = None

    for line in md_text.split("\n"):
        h1 = re.match(r"^#\s+(.+)", line)
        if h1:
            header_meta = []
            continue

        meta = re.match(r"^\*\*(.+?):\*\*\s*(.+?)\s*$", line)
        if meta and not current:
            val = _clean_md(meta.group(2).rstrip("  "))
            if val:
                header_meta.append(f"{meta.group(1)}: {val}")
            continue

        h2 = re.match(r"^##\s+(?:\d+\.\s*)?(.+)", line)
        if h2:
            if current:
                sections.append(current)
            current = {"title": _clean_md(h2.group(1).strip()), "bullets": []}
            continue

        if line.strip() == "---" or not line.strip():
            continue
        if line.strip().startswith("```"):
            continue
        if current is None:
            continue

        s = line.strip()

        if re.match(r"^\|.*\|.*\|$", s):
            if re.match(r"^\|[-:\s|]+\|$", s):
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            row = " | ".join(_clean_md(c) for c in cells if _clean_md(c))
            if row:
                current["bullets"].append(row)
            continue

        if s.startswith(("> ", ">")):
            bullet = _clean_md(s.lstrip("> "))
            if bullet:
                current["bullets"].append(bullet)
            continue

        if s.startswith(("- ", "* ")):
            bullet = _clean_md(s[2:])
            if bullet:
                current["bullets"].append(bullet)
            continue

        if re.match(r"^### ", s):
            sub = _clean_md(s.lstrip("# "))
            if sub:
                current["bullets"].append(f"[{sub}]")
            continue

        bullet = _clean_md(s)
        if bullet:
            current["bullets"].append(bullet)

    if current:
        sections.append(current)

    return header_meta, sections


def _potx_to_tmp_pptx(tmpl_path: Path) -> Path:
    """Convert .potx to a temp .pptx by patching Content_Types."""
    tmp = Path(tempfile.mktemp(suffix=".pptx"))
    shutil.copy2(tmpl_path, tmp)
    with zipfile.ZipFile(tmp, "r") as zin:
        items = [(n, zin.read(n)) for n in zin.namelist()]
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in items:
            if name == "[Content_Types].xml":
                data = data.replace(
                    b"application/vnd.openxmlformats-officedocument"
                    b".presentationml.template.main+xml",
                    b"application/vnd.openxmlformats-officedocument"
                    b".presentationml.presentation.main+xml",
                )
            zout.writestr(name, data)
    return tmp


def _delete_all_slides(prs) -> None:
    """Remove every slide from a Presentation object cleanly."""
    from lxml import etree

    while True:
        sldIdLst = prs.slides._sldIdLst
        if len(sldIdLst) == 0:
            break
        sldId = sldIdLst[0]
        rId = sldId.get(
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        ) or sldId.get("r:id")
        if rId:
            prs.part.drop_rel(rId)
        sldIdLst.remove(sldId)


def build_report_pptx(
    out_dir: Path,
    template_vars: dict | None = None,
) -> Path:
    from pptx import Presentation as Prs
    from pptx.util import Pt

    out_dir = Path(out_dir)
    tv = template_vars or {}

    report_md = out_dir / "execution_report.md"
    if not report_md.exists():
        raise FileNotFoundError(report_md)

    header_meta, sections = _parse_report_sections(
        report_md.read_text(encoding="utf-8")
    )

    tmpl = out_dir / "presentation_template.potx"
    if not tmpl.exists():
        tmpl = out_dir / "presentation_template.pptx"

    tmp_file: Path | None = None
    if tmpl.exists() and tmpl.suffix.lower() == ".potx":
        tmp_file = _potx_to_tmp_pptx(tmpl)
        prs = Prs(str(tmp_file))
    elif tmpl.exists():
        prs = Prs(str(tmpl))
    else:
        prs = Prs()

    _delete_all_slides(prs)

    if tmp_file and tmp_file.exists():
        tmp_file.unlink(missing_ok=True)

    # Slide 1: Title
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.placeholders[0].text = "Execution Report"
    for p in slide.placeholders[0].text_frame.paragraphs:
        for run in p.runs:
            run.font.size = Pt(48)

    team = tv.get("pptx_team_line", tv.get("team_members_for_tasks", ""))
    subtitle = tv.get("pptx_subtitle", tv.get("course_program_name", ""))
    sub_parts = [team, subtitle] if team or subtitle else header_meta[:3]
    year = str(datetime.now(UTC).year)
    if subtitle and year not in subtitle:
        sub_parts.append(year)
    slide.placeholders[1].text = "\n".join(p for p in sub_parts if p)

    # Content slides
    for section in sections:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.placeholders[0].text = section["title"]

        bullets = section.get("bullets", [])
        if not bullets:
            continue

        try:
            tf = slide.placeholders[1].text_frame
        except (KeyError, IndexError):
            continue
        tf.clear()
        for j, bullet in enumerate(bullets):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.text = _clean_md(bullet)
            p.level = 0
            p.font.size = Pt(18)

    dest = out_dir / "execution_report.pptx"
    prs.save(str(dest))
    print(f"  Execution report PPTX saved: {dest}")
    return dest
