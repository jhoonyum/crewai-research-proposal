"""
PPTX generator — fills a Google Slides template with content parsed from
presentation_slides.md and final_proposal.md.

The template's theme / fonts / colors are preserved so you can restyle
freely in Google Slides after re-uploading.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

_DEFAULT_TEAM = "Research Team"
_DEFAULT_SUBTITLE = "Graduate capstone project"

_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC = re.compile(r"\*(.+?)\*")


# ── Markdown Parsers ─────────────────────────────────────────

def _clean(text: str) -> str:
    text = _MD_BOLD.sub(r"\1", text)
    text = _MD_ITALIC.sub(r"\1", text)
    text = re.sub(r"^\s*Content:\s*", "", text)
    return text.replace(":**", ":").replace("**", "").strip()


def _parse_slides_md(text: str) -> list[dict]:
    slides: list[dict] = []
    current: dict | None = None

    for line in text.split("\n"):
        heading = re.match(r"^###?\s+\*?\*?Slide\s+\d+[:\s]*(.+?)(?:\*\*)?$", line)
        if heading:
            if current:
                slides.append(current)
            current = {"title": heading.group(1).strip().strip("*"), "bullets": []}
            continue

        if current is None:
            continue

        s = line.strip()
        if s.startswith("*   **Title:**"):
            current["title"] = s.replace("*   **Title:**", "").strip()
        elif s.startswith("*   **Authors:**"):
            current.setdefault("meta", []).append(s.replace("*   **Authors:**", "").strip())
        elif s.startswith("*   **Affiliation:**"):
            current.setdefault("meta", []).append(s.replace("*   **Affiliation:**", "").strip())
        elif s.startswith("*   **Date:**"):
            current.setdefault("meta", []).append("2026")
        elif s.startswith(("*   ", "-   ")):
            bullet = s.lstrip("*- ").strip()
            if bullet.lower().startswith(("visual suggestion", "**visual")):
                continue
            if bullet in ("**Content:**", "Content:**"):
                continue
            bullet = re.sub(r"^\*\*Content:\*\*\s*", "", bullet)
            bullet = _clean(bullet)
            if bullet:
                current["bullets"].append(bullet)
        elif re.match(r"^\s+\d+\.\s+", line) or re.match(r"^\s+[-*]\s+", line):
            bullet = re.sub(r"^\s*\d+\.\s+", "", line).strip()
            bullet = re.sub(r"^\s*[-*]\s+", "", bullet).strip()
            if bullet.lower().startswith(("visual suggestion", "**visual")):
                continue
            bullet = _clean(bullet)
            if bullet:
                current["bullets"].append(bullet)

    if current:
        slides.append(current)
    return slides


def _parse_proposal_title(text: str) -> str:
    lines = text.split("\n")
    for i, line in enumerate(lines):
        stripped = line.strip().strip("*").strip("#").strip("*").strip()
        if re.match(r"^(\d+\.\s*)?title\s*$", stripped, re.IGNORECASE):
            for subsequent in lines[i + 1 :]:
                candidate = subsequent.strip().strip("*").strip("#").strip("*").strip()
                if candidate and len(candidate) > 10:
                    return candidate
    return "Research Proposal"


# ── Slide Population ─────────────────────────────────────────

def _set_font_size(placeholder, size_pt: int) -> None:
    for paragraph in placeholder.text_frame.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(size_pt)


def _fill_title_slide(
    slide,
    data: dict,
    title: str,
    *,
    team_names: str,
    subtitle: str,
) -> None:
    slide.placeholders[0].text = title or data.get("title", "Research Proposal")
    _set_font_size(slide.placeholders[0], 48)
    sub_parts = [team_names, subtitle]
    year = str(datetime.now(UTC).year)
    if year not in subtitle:
        sub_parts.append(year)
    slide.placeholders[1].text = "\n".join(sub_parts)


def _fill_content_slide(slide, data: dict) -> None:
    slide.placeholders[0].text = data.get("title", "")
    bullets = data.get("bullets", [])
    if not bullets:
        return
    tf = slide.placeholders[1].text_frame
    tf.clear()
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = _clean(bullet)
        p.level = 0
        p.font.size = Pt(24)


# ── Post-processing ──────────────────────────────────────────

_RE_NEXTSTEPS = re.compile(r"^next\s*steps?\b", re.IGNORECASE)
_RE_THANKYOU = re.compile(r"^thank\s*you\b", re.IGNORECASE)
_RE_QUESTIONS = re.compile(r"^\s*questions\s*\??\s*$", re.IGNORECASE)


def _is_qa_slide(slide) -> bool:
    """Return True if a slide is already a standalone Q&A / Thank-you slide."""
    title = slide.placeholders[0].text.strip() if 0 in {
        ph.placeholder_format.idx for ph in slide.placeholders
    } else ""
    return bool(_RE_THANKYOU.match(title) or _RE_QUESTIONS.match(title))


def _ensure_closing_slides(prs: Presentation) -> None:
    """Ensure the presentation ends with separate Next-Steps and Q&A slides.

    Scans every slide (last first) for mixed-in next-steps / thank-you
    content, splits them out, and guarantees a Q&A closing slide exists.
    Works regardless of the AI-generated content structure.
    """
    slides = list(prs.slides)
    if len(slides) < 2:
        return

    if _is_qa_slide(slides[-1]):
        return

    nextsteps_lines: list[str] = []
    thankyou_text = ""

    for slide in reversed(slides[1:]):
        try:
            body_ph = slide.placeholders[1]
        except (KeyError, IndexError):
            continue

        paragraphs = body_ph.text_frame.paragraphs
        keep: list[str] = []
        ns_buf: list[str] = []
        in_ns = False

        for p in paragraphs:
            line = p.text.strip()
            if not line:
                continue
            if _RE_THANKYOU.match(line) or _RE_QUESTIONS.match(line):
                if not thankyou_text:
                    thankyou_text = line
                continue
            if _RE_NEXTSTEPS.match(line):
                in_ns = True
                continue
            if in_ns:
                ns_buf.append(line)
            else:
                keep.append(line)

        if not ns_buf and not thankyou_text:
            continue

        if ns_buf and not nextsteps_lines:
            nextsteps_lines = ns_buf

        title_ph = slide.placeholders[0]
        orig_title = title_ph.text.strip()
        if re.search(r"&\s*next\s*steps?", orig_title, re.IGNORECASE):
            title_ph.text = re.sub(
                r"\s*&\s*next\s*steps?", "", orig_title, flags=re.IGNORECASE,
            ).strip()

        if keep:
            tf = body_ph.text_frame
            tf.clear()
            for i, line in enumerate(keep):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.text = line
                p.level = 0
                p.font.size = Pt(24)

        break

    if not thankyou_text:
        thankyou_text = "Thank you. Questions?"

    if nextsteps_lines:
        ns_slide = prs.slides.add_slide(prs.slide_layouts[1])
        ns_slide.placeholders[0].text = "Next Steps"
        ns_tf = ns_slide.placeholders[1].text_frame
        ns_tf.clear()
        for i, line in enumerate(nextsteps_lines):
            p = ns_tf.paragraphs[0] if i == 0 else ns_tf.add_paragraph()
            p.text = line
            p.level = 0
            p.font.size = Pt(24)

    qa_slide = prs.slides.add_slide(prs.slide_layouts[0])
    qa_slide.placeholders[0].text = thankyou_text
    _set_font_size(qa_slide.placeholders[0], 48)
    qa_slide.placeholders[1].text = ""


# ── Template Loader ──────────────────────────────────────────

def _load_template(tmpl_path: Path) -> Presentation:
    """Load a .pptx or .potx template, converting content-type if needed."""
    if tmpl_path.suffix.lower() == ".potx":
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
        prs = Presentation(str(tmp))
        tmp.unlink(missing_ok=True)
        return prs
    return Presentation(str(tmpl_path))


# ── Public API ───────────────────────────────────────────────

def build_presentation(
    output_dir: str | Path,
    template_path: str | Path | None = None,
    team_names: str | None = None,
    subtitle: str | None = None,
) -> Path:
    out = Path(output_dir)

    if template_path:
        tmpl = Path(template_path)
    else:
        tmpl = out / "presentation_template.potx"
        if not tmpl.exists():
            tmpl = out / "presentation_template.pptx"

    team_line = (team_names or "").strip() or _DEFAULT_TEAM
    sub_line = (subtitle or "").strip() or _DEFAULT_SUBTITLE

    if tmpl.exists():
        prs = _load_template(tmpl)
    else:
        print(f"  [Warning] Template not found: {tmpl} — using blank.")
        prs = Presentation()

    proposal_title = _parse_proposal_title(
        (out / "final_proposal.md").read_text(encoding="utf-8"))
    slide_data = _parse_slides_md(
        (out / "presentation_slides.md").read_text(encoding="utf-8"))

    existing = list(prs.slides)

    def _is_qa_data(d: dict) -> bool:
        return not d.get("bullets") and bool(
            _RE_THANKYOU.match(d.get("title", ""))
            or _RE_QUESTIONS.match(d.get("title", ""))
        )

    for i in range(min(len(existing), len(slide_data))):
        if i == 0:
            _fill_title_slide(
                existing[i],
                slide_data[i],
                proposal_title,
                team_names=team_line,
                subtitle=sub_line,
            )
        else:
            _fill_content_slide(existing[i], slide_data[i])

    for i in range(len(existing), len(slide_data)):
        d = slide_data[i]
        if i == 0:
            slide = prs.slides.add_slide(prs.slide_layouts[0])
            _fill_title_slide(
                slide, d, proposal_title,
                team_names=team_line, subtitle=sub_line,
            )
        elif _is_qa_data(d):
            slide = prs.slides.add_slide(prs.slide_layouts[0])
            slide.placeholders[0].text = d["title"]
            _set_font_size(slide.placeholders[0], 48)
            slide.placeholders[1].text = ""
        else:
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            _fill_content_slide(slide, d)

    _ensure_closing_slides(prs)

    dest = out / "presentation.pptx"
    prs.save(str(dest))
    total = len(prs.slides)
    print(f"\n  Presentation saved: {dest}")
    print(f"  Template: {tmpl}")
    print(f"  Total slides: {total}\n")
    return dest


if __name__ == "__main__":
    from proposal_crew.paths import REPO_ROOT

    build_presentation(REPO_ROOT / "output")
