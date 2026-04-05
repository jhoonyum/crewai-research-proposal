"""
Research Proposal Flow — CrewAI multi-agent orchestrator.

Token-optimised (same LLM models), stability-first:
  • Academic tools: env PROPOSAL_TOOL_PAGE_SIZE, PROPOSAL_TOOL_ABSTRACT_CHARS,
    PROPOSAL_TOOL_OMIT_ABSTRACT (see academic_search_tools.py)
  • Memory embedder: embedding_config.crew_embedder_spec() — env PROPOSAL_MEMORY_EMBEDDING
    (auto | openai | google | sentence-transformer); see embedding_config.py
  • Crew 1 tasks: output_pydantic + output_file (CrewAI Tasks API)
  • respect_context_window=True, cache=True; memory tunable via env (below)
  • Domain/cohort: config/project.example.yaml + optional gitignored project.yaml
  • Cost env (optional): PROPOSAL_CREW_MEMORY, PROPOSAL_MAX_LOOPS,
    PROPOSAL_CREW1_MAX_ITER; PROPOSAL_COMPACT_BRIEF_JSON=1 trims JSON (default 0 = quality)
  • Checkpoints to output/flow_checkpoint.json after each major step
  • kickoff retries with backoff for transient API errors
  • Stdout/stderr tee to output/agent_transcript_log.txt only after CLI parse (not on import)
  • PROPOSAL_FLOW_PLOT=1 to emit Flow.plot (default off — faster, fewer side files)
  • Run:  python -m proposal_crew   |  python -m proposal_crew --pilot
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import argparse
import atexit
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=True)

import yaml
from pydantic import BaseModel, Field
from crewai import LLM, Agent, Task, Crew, Process
from crewai.flow.flow import Flow, listen, start

from .embedding_config import crew_embedder_spec
from .paths import CONFIG_DIR, OUTPUT_DIR, PAPERS_DIR, REPO_ROOT, TEAM_DIR
from .project_config import (
    build_template_vars,
    pptx_options_from_project,
    substitute_placeholders,
    warn_if_unresolved_placeholders,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────
# 0b. Dual Logger — tee stdout+stderr to transcript file
# ──────────────────────────────────────────────────────────────
class _DualWriter:
    """Write to both a terminal stream and a log file (line-safe for long runs)."""

    def __init__(self, stream, log_path: Path) -> None:
        self._stream = stream
        self._log = open(log_path, "w", encoding="utf-8")

    def write(self, msg: str) -> int:
        self._stream.write(msg)
        self._log.write(msg)
        self._log.flush()
        return len(msg)

    def flush(self) -> None:
        self._stream.flush()
        self._log.flush()

    def fileno(self) -> int:
        return self._stream.fileno()

    def close(self) -> None:
        try:
            self._log.flush()
            self._log.close()
        except OSError:
            pass


_stdout_wr: _DualWriter | None = None
_stderr_wr: _DualWriter | None = None
_orig_stdout: Any = None
_orig_stderr: Any = None
_tee_installed = False


def _install_output_tee() -> None:
    """Tee stdout/stderr to output/agent_transcript_log.txt (safe for tests: only from run_cli)."""
    global _stdout_wr, _stderr_wr, _orig_stdout, _orig_stderr, _tee_installed
    if _tee_installed:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / "agent_transcript_log.txt"
    _orig_stdout = sys.stdout
    _orig_stderr = sys.stderr
    _stdout_wr = _DualWriter(sys.__stdout__, log_path)
    _stderr_wr = _DualWriter(sys.__stderr__, log_path)
    sys.stdout = _stdout_wr  # type: ignore[assignment]
    sys.stderr = _stderr_wr  # type: ignore[assignment]
    _tee_installed = True

    def _restore_streams() -> None:
        global _tee_installed
        try:
            if _stdout_wr is not None:
                _stdout_wr.close()
            if _stderr_wr is not None:
                _stderr_wr.close()
        finally:
            sys.stdout = _orig_stdout
            sys.stderr = _orig_stderr
            _tee_installed = False

    atexit.register(_restore_streams)


# ──────────────────────────────────────────────────────────────
# 1. YAML Config
# ──────────────────────────────────────────────────────────────
def _load_yaml(name: str) -> dict[str, Any]:
    data = yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


if not (CONFIG_DIR / "project.yaml").is_file():
    print(
        "  [config] No config/project.yaml — using project.example.yaml only.\n"
        "           Copy config/project.example.yaml → config/project.yaml (gitignored).\n"
    )

_TEMPLATE_VARS: dict[str, str] = build_template_vars(CONFIG_DIR)
agents_cfg: dict[str, Any] = substitute_placeholders(
    _load_yaml("agents.yaml"), _TEMPLATE_VARS
)
tasks_cfg: dict[str, Any] = substitute_placeholders(
    _load_yaml("tasks.yaml"), _TEMPLATE_VARS
)

warn_if_unresolved_placeholders(agents_cfg, "agents.yaml")
warn_if_unresolved_placeholders(tasks_cfg, "tasks.yaml")

_CHECKPOINT_PATH = OUTPUT_DIR / "flow_checkpoint.json"

_DENSITY_PREFIX = (
    "IMPORTANT: Use ALL available tools as instructed — do NOT skip tool calls. "
    "Synthesize results in your own words; cite as (FirstAuthor et al., Year). "
    "Label each citation source: [PubMed], [arXiv], [S2], [OpenAlex], [PDF], [EPMC].\n\n"
)


_TASK_DISPLAY_NAMES: dict[str, str] = {
    "trend_analysis_task": "Academic Trend Analysis",
    "resource_profiling_task": "Team Capability Profiling",
    "professor_matching_task": "Institutional & Advisor Profiling",
    "ideation_synthesis_task": "Research Topic Ideation & Synthesis",
    "drafting_outline_task": "Proposal Drafting & Outline",
    "review_and_verdict_task": "Peer Review & Feasibility Verdict",
    "proposal_writing_task": "Final Proposal Generation",
    "presentation_outline_task": "Presentation Outline Generation",
}


def _task_cfg(key: str) -> dict[str, Any]:
    cfg: dict[str, Any] = dict(tasks_cfg[key])
    cfg["description"] = _DENSITY_PREFIX + cfg["description"]
    cfg.setdefault("name", _TASK_DISPLAY_NAMES.get(key, key.replace("_", " ").title()))
    return cfg


def _env_truthy(key: str, default: bool = True) -> bool:
    v = os.getenv(key, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


def _task_output_text(t) -> str:
    pyd = getattr(t, "pydantic", None)
    if pyd is not None:
        if _env_truthy("PROPOSAL_COMPACT_BRIEF_JSON", False):
            return pyd.model_dump_json()
        return pyd.model_dump_json(indent=2)
    return t.raw or ""


def _persist_checkpoint(flow: ResearchProposalFlow, step: str) -> None:
    payload = {
        "step": step,
        "loop_count": flow.state.loop_count,
        "is_passed": flow.state.is_passed,
        "ideation_briefs": flow.state.ideation_briefs,
        "proposal_drafts": flow.state.proposal_drafts,
        "review_feedback": flow.state.review_feedback,
    }
    _CHECKPOINT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [checkpoint] {step} -> {_CHECKPOINT_PATH.name}")


def _kickoff_with_retries(crew: Crew, *, inputs: dict[str, Any], attempts: int = 8) -> Any:
    delay = 40.0
    last_exc: BaseException | None = None
    for i in range(attempts):
        try:
            return crew.kickoff(inputs=inputs)
        except Exception as exc:
            last_exc = exc
            err = str(exc).lower()
            transient = any(
                x in err
                for x in ("429", "rate", "timeout", "503", "502", "504", "overloaded")
            )
            if transient and i < attempts - 1:
                print(
                    f"  [kickoff retry {i + 1}/{attempts}] backing off {delay:.0f}s — {exc!r}"
                )
                time.sleep(delay)
                delay = min(delay * 1.45, 900.0)
            else:
                raise
    if last_exc:
        raise last_exc
    raise RuntimeError("kickoff failed")


def _on_task_complete(output) -> None:
    desc = (getattr(output, "description", None) or "?")[:56]
    raw = getattr(output, "raw", None) or ""
    print(f"  [task done] {desc}… ({len(raw)} chars)")


# ──────────────────────────────────────────────────────────────
# 2. LLMs
# ──────────────────────────────────────────────────────────────
llm = LLM(
    model="gemini/gemini-2.5-flash",
    temperature=0.4,
    max_tokens=4096,
    timeout=300,
    max_retries=5,
)

llm_premium = LLM(
    model="gemini/gemini-2.5-pro",
    temperature=0.4,
    max_tokens=4096,
    timeout=300,
    max_retries=5,
)


# ──────────────────────────────────────────────────────────────
# 3. Tools + PDF inventory
# ──────────────────────────────────────────────────────────────
def _list_pdfs(directory: Path, label: str = "directory") -> str:
    """Inventory for task prompts. Uses absolute paths so PDFSearchTool works from any cwd."""
    if not directory.is_dir():
        return f"(No {label} directory found at {directory})"
    pdfs = sorted(directory.rglob("*.pdf"))
    if not pdfs:
        return f"(No PDF files found under {directory})"
    lines = [
        f"(Use these exact absolute paths as the `pdf` argument to PDFSearchTool; "
        f"do not shorten or guess filenames.)",
    ]
    lines.extend(f"  - {p.resolve()}" for p in pdfs)
    return "\n".join(lines)


def _build_tools(
    *, search: bool = False, pdf: bool = False, academic: bool = False
) -> list:
    tools: list = []
    try:
        if search:
            from crewai_tools import SerperDevTool

            if os.getenv("SERPER_API_KEY"):
                tools.append(SerperDevTool())
        if pdf:
            from crewai_tools import PDFSearchTool

            tools.append(PDFSearchTool())
        if academic:
            from .academic_search_tools import (
                pubmed_search,
                arxiv_search,
                semantic_scholar_search,
                openalex_search,
                crossref_search,
                europe_pmc_search,
                openalex_author_papers,
                openalex_institution_papers,
            )

            tools.extend([
                pubmed_search, arxiv_search, semantic_scholar_search,
                openalex_search, crossref_search, europe_pmc_search,
                openalex_author_papers, openalex_institution_papers,
            ])
    except ImportError:
        pass
    return tools


# ──────────────────────────────────────────────────────────────
# 3b. Mandatory pre-search — PARALLEL per-API workers
#     Each API: 5 queries → error retry 3× at 60s → if 0 results
#     → 5 more fallback queries with same retry → give up
# ──────────────────────────────────────────────────────────────
def _call_tool(fn, *args, **kwargs) -> str:
    """Call a CrewAI @tool function directly, handling BaseTool wrapper."""
    if hasattr(fn, "_run"):
        return fn._run(*args, **kwargs)
    return fn(*args, **kwargs)


_NO_RESULT_MARKERS = ("No PubMed results", "No arXiv results",
                      "No Semantic Scholar results", "No OpenAlex",
                      "No Europe PMC results", "No Crossref results")
_ERROR_MARKERS = ("error:", "Error:", "error —")


def _has_papers(text: str) -> bool:
    """True if the result text contains actual papers (not empty/error).

    Only checks the FIRST LINE (header) for no-result / error markers,
    so paper abstracts containing words like 'error' won't cause false negatives.
    """
    if not text or len(text.strip()) < 20:
        return False
    first_line = text.split("\n", 1)[0]
    if any(m in first_line for m in _NO_RESULT_MARKERS):
        return False
    if any(m in first_line for m in _ERROR_MARKERS):
        return False
    import re as _re
    if _re.search(r"(?<!\d)0 papers", first_line):
        return False
    return True


def _is_api_error(text: str) -> bool:
    return any(m in text for m in _ERROR_MARKERS)


def _try_query(api_fn: Any, query: str, label: str,
               max_retries: int = 3, retry_delay: int = 60) -> str:
    """Try a single query against one API. On error, retry up to max_retries
    times with retry_delay seconds between attempts."""
    last_out = ""
    for attempt in range(1, max_retries + 1):
        try:
            if "|" in query and "Author" in label:
                parts = query.split("|", 1)
                out = str(_call_tool(api_fn, parts[0], parts[1]))
            else:
                out = str(_call_tool(api_fn, query))
            if _is_api_error(out):
                last_out = out
                if attempt < max_retries:
                    print(f"    [{label}] Error on '{query[:40]}' "
                          f"(attempt {attempt}/{max_retries}), retry in {retry_delay}s...")
                    time.sleep(retry_delay)
                    continue
                return out
            return out
        except Exception as exc:
            last_out = f"Error: {exc}"
            if attempt < max_retries:
                print(f"    [{label}] Exception on '{query[:40]}' "
                      f"(attempt {attempt}/{max_retries}), retry in {retry_delay}s...")
                time.sleep(retry_delay)
                continue
            return last_out
    return last_out



def _run_mandatory_web_searches(template_vars: dict[str, str]) -> str:
    """Pre-search: advisor author lookups ONLY.

    Purpose: understand what the advisors have published so agents can
    align topic proposals with advisor expertise.
    Heavy academic search (PubMed, S2, arXiv, etc.) happens later in
    _run_novelty_verification after Crew 1 proposes specific topics.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .academic_search_tools import openalex_author_papers

    advisors: list[dict] = []
    try:
        import yaml
        cfg_path = CONFIG_DIR / "project.yaml"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f) or {}
            advisors = cfg.get("advisors", [])
    except Exception:
        pass

    author_queries: list[tuple[str, str]] = []
    seen: set[str] = set()

    pilot_author = template_vars.get("pilot_openalex_author_name", "")
    pilot_kw = template_vars.get("pilot_openalex_author_keywords", "")
    if pilot_author and pilot_kw:
        author_queries.append((pilot_author, pilot_kw[:60]))
        seen.add(pilot_author)

    for adv in advisors:
        aname = adv.get("name", "")
        if aname and aname not in seen:
            seen.add(aname)
            aw = adv.get("area", "").replace(",", "").split()
            kw = " ".join(aw[:3])
            author_queries.append((aname, kw))

    if not author_queries:
        return "=== ADVISOR RESEARCH CONTEXT ===\n(No advisors configured)\n"

    print(f"\n  [pre-search] Looking up {len(author_queries)} advisor(s) "
          f"on OpenAlex (3× retry at 60s on error)...\n")

    results: list[tuple[str, str]] = []

    def _fetch_author(name: str, keywords: str) -> tuple[str, str]:
        out = _try_query(openalex_author_papers, f"{name}|{keywords}",
                         "OpenAlex Author", max_retries=3, retry_delay=60)
        return name, out

    with ThreadPoolExecutor(max_workers=len(author_queries)) as pool:
        futures = {pool.submit(_fetch_author, n, k): n
                   for n, k in author_queries}
        for future in as_completed(futures):
            name = futures[future]
            try:
                n, out = future.result()
                ok = _has_papers(out)
                if len(out) > 5000:
                    out = out[:5000] + "\n... (truncated)"
                results.append((n, out))
                if ok:
                    tag = "OK   "
                elif _is_api_error(out):
                    tag = "APIERR"
                else:
                    tag = "EMPTY"
                print(f"  [pre-search] {tag} Advisor: {n}")
            except Exception as exc:
                results.append((name, f"Error: {exc}"))
                print(f"  [pre-search] ERR   Advisor: {name} — {exc}")

    sections = [f"### Advisor: {n}\n{out}" for n, out in results]
    ok_count = sum(1 for _, out in results if _has_papers(out))

    print(f"\n  [pre-search] Done — {ok_count}/{len(results)} advisors found\n")

    return (
        f"=== ADVISOR RESEARCH CONTEXT ({ok_count} advisors found) ===\n\n"
        + "\n\n---\n\n".join(sections)
        + "\n\n=== END ADVISOR RESEARCH CONTEXT ===\n"
    )


def _run_novelty_verification(briefs_text: str) -> str:
    """Extract gap/topic titles and verify novelty via MASSIVE parallel search.

    For each gap, generates multiple short keyword queries and fires them
    across all 5 APIs simultaneously. This maximises coverage and speed.
    """
    import json as _json
    import re as _re
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from itertools import combinations

    from .academic_search_tools import (
        arxiv_search,
        europe_pmc_search,
        openalex_search,
        pubmed_search,
        semantic_scholar_search,
    )

    # --- 1. Extract gap/topic titles from Crew 1 output ---
    titles: list[str] = []

    for block in _re.findall(r'\{[^{}]*"title"\s*:\s*"[^"]+?"[^{}]*\}', briefs_text, _re.DOTALL):
        try:
            obj = _json.loads(block)
            t = obj.get("title", "").strip()
            if len(t) > 10 and t not in titles:
                titles.append(t)
        except _json.JSONDecodeError:
            pass

    for m in _re.finditer(r'"title"\s*:\s*"([^"]{10,200})"', briefs_text):
        t = m.group(1).strip()
        if t not in titles:
            titles.append(t)

    if not titles:
        for line in briefs_text.split("\n"):
            cleaned = line.strip().strip("*").strip("#").strip("*").strip()
            m = _re.match(
                r'^(?:gap|topic|candidate|idea)[\s_]*\d*[\s:.)\-]*(.{15,120})',
                cleaned,
                _re.IGNORECASE,
            )
            if m:
                val = m.group(1).strip().rstrip(".").rstrip(",")
                if val not in titles:
                    titles.append(val)

    titles = list(dict.fromkeys(titles))[:5]

    if not titles:
        print("  [novelty-check] No gap titles extracted — skipping.")
        return ""

    # --- 2. Generate multiple short keyword queries per gap ---
    stop = {"the", "and", "for", "with", "from", "in", "of", "a", "an", "to",
            "on", "its", "are", "was", "by", "at", "is", "as", "or", "be",
            "via", "toward", "towards", "into", "based", "driven", "using",
            "approach", "novel", "new", "study", "framework", "analysis",
            "impact", "role", "effect", "model", "system", "method"}

    def _multi_queries(title: str, max_q: int = 5) -> list[str]:
        """Generate up to max_q diverse short keyword queries from a title."""
        words = [w for w in title.split() if len(w) > 2 and w.lower() not in stop]
        queries: list[str] = []
        if len(words) >= 4:
            queries.append(" ".join(words[:4]))
        if len(words) >= 3:
            queries.append(" ".join(words[-3:]))
        if len(words) >= 5:
            queries.append(" ".join(words[1:4]))
            queries.append(" ".join([words[0], words[2], words[-1]]))
        for combo in combinations(words, min(3, len(words))):
            q = " ".join(combo)
            if q not in queries:
                queries.append(q)
            if len(queries) >= max_q:
                break
        if not queries and words:
            queries.append(" ".join(words[:3]))
        return list(dict.fromkeys(queries))[:max_q]

    search_apis = [
        ("PubMed", pubmed_search),
        ("arXiv", arxiv_search),
        ("OpenAlex", openalex_search),
        ("Europe PMC", europe_pmc_search),
        ("Semantic Scholar", semantic_scholar_search),
    ]

    retry_cfg: dict[str, tuple[int, int]] = {
        "arXiv": (1, 10),
        "Semantic Scholar": (2, 10),
    }
    default_retry = (2, 10)

    # --- 3. Build job list: gap × query × API ---
    jobs: list[tuple[int, str, str, Any]] = []
    for i, title in enumerate(titles):
        queries = _multi_queries(title)
        print(f"  [novelty-check] Gap {i+1}: \"{title[:70]}\"")
        for qn, q in enumerate(queries):
            print(f"    q{qn+1}: \"{q}\"")
        for q in queries:
            for label, tool_fn in search_apis:
                jobs.append((i, label, q, tool_fn))

    total_jobs = len(jobs)
    n_queries_per_gap = [len(_multi_queries(t)) for t in titles]
    print(f"\n  [novelty-check] {len(titles)} gap(s) × ~{n_queries_per_gap[0]} queries × "
          f"{len(search_apis)} APIs = {total_jobs} parallel searches\n")

    # --- 4. Execute all searches in parallel ---
    gap_results: dict[int, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))

    def _exec(gap_idx: int, label: str, query: str, tool_fn: Any):
        retries, delay = retry_cfg.get(label, default_retry)
        out = _try_query(tool_fn, query, label, max_retries=retries, retry_delay=delay)
        return gap_idx, label, query, out

    max_workers = min(total_jobs, 30)
    ok_count = 0
    empty_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_exec, gi, lbl, q, fn): (gi, lbl, q)
                   for gi, lbl, q, fn in jobs}
        for future in as_completed(futures):
            gi, lbl, q = futures[future]
            try:
                _, _, used_q, out = future.result()
                has = _has_papers(out)
                if has:
                    ok_count += 1
                    if len(out) > 2500:
                        out = out[:2500] + "\n... (truncated)"
                    gap_results[gi][lbl].append((used_q, out))
                    print(f"  [novelty-check] ✓ Gap {gi+1} × {lbl}: '{used_q[:40]}'")
                else:
                    empty_count += 1
            except Exception as exc:
                empty_count += 1
                print(f"  [novelty-check] ✗ Gap {gi+1} × {lbl}: {exc}")

    # --- 5. Assemble results ---
    sections: list[str] = []
    for i, title in enumerate(titles):
        lines = [f"### Gap {i + 1}: \"{title}\""]
        gap_paper_count = 0
        for lbl, _ in search_apis:
            hits = gap_results[i].get(lbl, [])
            if hits:
                best = max(hits, key=lambda h: len(h[1]))
                q_used, content = best
                hit_count = content.count("**") // 2
                gap_paper_count += hit_count
                lines.append(f"**{lbl}** ({hit_count} papers, query: '{q_used[:50]}'):\n{content}")
                if len(hits) > 1:
                    other_qs = [h[0] for h in hits if h[0] != q_used]
                    if other_qs:
                        lines.append(f"  (also found results with: {', '.join(repr(q[:30]) for q in other_qs[:3])})")
            else:
                lines.append(f"**{lbl}**: no results")
        sections.append("\n".join(lines))
        print(f"  [novelty-check] Gap {i + 1} total: ~{gap_paper_count} papers across APIs")

    print(f"\n  [novelty-check] Done — {ok_count} successful / {empty_count} empty "
          f"out of {total_jobs} searches.\n")
    return "\n\n---\n\n".join(sections)


# ──────────────────────────────────────────────────────────────
# 4. Structured output schemas
# ──────────────────────────────────────────────────────────────
class ResearchGap(BaseModel):
    title: str = Field(max_length=400, description="Short gap name")
    closest_papers: list[str] = Field(description="3-5 closest prior papers (Author, Year) one line each")
    remaining_novelty: str = Field(max_length=3000, description="What remains unaddressed")
    course_methods: str = Field(max_length=1500, description="Curriculum methods applicable")


class AcademicGapBrief(BaseModel):
    gaps: list[ResearchGap] = Field(min_length=3, max_length=5)


class TeamCapabilityBrief(BaseModel):
    course_skills_summary: str = Field(max_length=5000)
    member_profiles: list[str] = Field(max_length=6)
    recommended_approaches: list[str] = Field(max_length=8)


class InstitutionalBrief(BaseModel):
    professor_profiles: list[str] = Field(max_length=6)
    intersection_direction: str = Field(max_length=5000)
    available_infrastructure: str = Field(max_length=3000)


# ──────────────────────────────────────────────────────────────
# 5. Guardrails
# ──────────────────────────────────────────────────────────────
def _verdict_guardrail(output) -> tuple[bool, Any]:
    """Ensure review verdict contains [Pass] or [Revise]."""
    text = output.raw.upper() if hasattr(output, "raw") else str(output).upper()
    if "[PASS]" in text or "[REVISE]" in text:
        return (True, output)
    return (False, "Output must contain exactly [Pass] or [Revise]. Please re-evaluate.")


def _min_length_guardrail(output) -> tuple[bool, Any]:
    """Ensure substantive output (>200 chars). Supports pydantic task outputs."""
    raw = getattr(output, "raw", None)
    pyd = getattr(output, "pydantic", None)
    text = raw if raw else (pyd.model_dump_json() if pyd is not None else str(output))
    if len(text) >= 200:
        return (True, output)
    return (False, "Output is too short (<200 chars). Provide a thorough analysis.")


# ──────────────────────────────────────────────────────────────
# 6. Agent factory — shared defaults for stability
# ──────────────────────────────────────────────────────────────
_AGENT_DEFAULTS: dict[str, Any] = dict(
    respect_context_window=True,
    max_retry_limit=3,
)


def _make_agent(
    config_key: str,
    *,
    model: LLM = llm,
    tools: list | None = None,
    max_iter: int = 25,
    max_execution_time: int | None = None,
    verbose: bool = False,
) -> Agent:
    return Agent(
        **agents_cfg[config_key],
        llm=model,
        tools=tools or [],
        max_iter=max_iter,
        verbose=verbose,
        max_execution_time=max_execution_time,
        **_AGENT_DEFAULTS,
    )


# ──────────────────────────────────────────────────────────────
# 7. Crew factory — shared defaults
# ──────────────────────────────────────────────────────────────
def _pilot_mode() -> bool:
    return os.getenv("PROPOSAL_PILOT", "").lower() in ("1", "true", "yes")


def _apply_pilot_tool_defaults() -> None:
    if not _pilot_mode():
        return
    os.environ.setdefault("PROPOSAL_TOOL_PAGE_SIZE", "5")
    os.environ.setdefault("PROPOSAL_TOOL_ABSTRACT_CHARS", "100")
    os.environ.setdefault("PROPOSAL_TOOL_OMIT_ABSTRACT", "1")
    from .academic_search_tools import refresh_tool_env_cache

    refresh_tool_env_cache()


def _make_crew(
    agents: list[Agent],
    tasks: list[Task],
    *,
    verbose: bool = False,
    planning: bool = False,
    max_rpm: int | None = None,
    output_log: str | None = None,
) -> Crew:
    use_memory = _env_truthy("PROPOSAL_CREW_MEMORY", False)
    crew_kw: dict[str, Any] = dict(
        agents=agents,
        tasks=tasks,
        process=Process.sequential,
        verbose=verbose,
        memory=use_memory,
        cache=True,
        planning=planning,
        planning_llm=llm if planning else None,
        max_rpm=max_rpm,
        output_log_file=output_log,
    )
    if use_memory:
        crew_kw["embedder"] = crew_embedder_spec()
    return Crew(**crew_kw)


# ──────────────────────────────────────────────────────────────
# 8. Flow State
# ──────────────────────────────────────────────────────────────
def _max_loops_from_env() -> int:
    raw = os.getenv("PROPOSAL_MAX_LOOPS", "3").strip()
    try:
        n = int(raw)
    except ValueError:
        return 3
    return max(1, min(n, 6))


class ProposalFlowState(BaseModel):
    ideation_briefs: str = ""
    proposal_drafts: str = ""
    review_feedback: str = ""
    is_passed: bool = False
    loop_count: int = 0
    max_loops: int = 3


# ──────────────────────────────────────────────────────────────
# 9. Flow
# ──────────────────────────────────────────────────────────────
class ResearchProposalFlow(Flow[ProposalFlowState]):

    # ── helpers ───────────────────────────────────────────────

    def _run_drafting_crew(self) -> str:
        self.state.loop_count += 1
        print(f"\n{'='*60}")
        print(f"  CREW 2  Drafting — iter {self.state.loop_count}/{self.state.max_loops}")
        print(f"{'='*60}\n")

        novelty_tools = _build_tools(academic=True)
        gen = _make_agent("lead_topic_generator", tools=novelty_tools, max_iter=30)
        arch = _make_agent("proposal_architect", max_iter=30)

        t_syn = Task(
            **_task_cfg("ideation_synthesis_task"),
            agent=gen,
            guardrails=[_min_length_guardrail],
            callback=_on_task_complete,
        )
        t_draft = Task(
            **_task_cfg("drafting_outline_task"),
            agent=arch,
            context=[t_syn],
            guardrails=[_min_length_guardrail],
            callback=_on_task_complete,
        )

        crew = _make_crew(
            [gen, arch],
            [t_syn, t_draft],
            output_log="output/crew2_log.json",
        )
        result = _kickoff_with_retries(
            crew,
            inputs={
                "ideation_briefs": self.state.ideation_briefs,
                "review_feedback": self.state.review_feedback or "First run.",
            },
        )
        self.state.proposal_drafts = result.raw
        self._log_tokens("crew2", result)
        _persist_checkpoint(self, "after_crew2_draft")
        return self.state.proposal_drafts

    def _run_review(self) -> str:
        print(f"\n{'='*60}\n  REVIEW  Critique & Verdict (Pro)\n{'='*60}\n")

        reviewer = _make_agent(
            "proposal_reviewer", model=llm_premium, max_iter=25
        )

        t_review = Task(
            **_task_cfg("review_and_verdict_task"),
            agent=reviewer,
            guardrails=[_min_length_guardrail, _verdict_guardrail],
            callback=_on_task_complete,
        )

        crew = _make_crew(
            [reviewer],
            [t_review],
            max_rpm=140,
            output_log="output/review_log.json",
        )
        result = _kickoff_with_retries(
            crew, inputs={"proposal_drafts": self.state.proposal_drafts}
        )
        self._log_tokens("review", result)

        text = result.raw
        if "[PASS]" in text.upper():
            self.state.is_passed = True
            self.state.review_feedback = text
            print("\n  ✓ PROPOSAL PASSED\n")
        else:
            self.state.is_passed = False
            self.state.review_feedback = text
            print("\n  ✗ REVISE requested\n")
        _persist_checkpoint(self, "after_review")
        return text

    @staticmethod
    def _log_tokens(label: str, result) -> None:
        usage = getattr(result, "token_usage", None)
        if usage:
            print(f"  [{label} tokens] {json.dumps(dict(usage), default=str)}")

    # ── flow steps ────────────────────────────────────────────

    @start()
    def trigger_ideation(self) -> str:
        self.state.max_loops = _max_loops_from_env()
        print(f"\n{'='*60}\n  CREW 1  Ideation & Context\n{'='*60}\n")

        paper_inv = _list_pdfs(PAPERS_DIR, "papers")
        team_inv = _list_pdfs(TEAM_DIR, "team")
        print(f"  Papers:\n{paper_inv}\n\n  Team docs:\n{team_inv}\n")

        # Mandatory web search — runs BEFORE agents, guarantees API data
        print(f"\n  --- Pre-search: calling academic APIs ---")
        web_results = _run_mandatory_web_searches(_TEMPLATE_VARS)
        print(f"  --- Pre-search complete ---\n")

        research_tools = _build_tools(search=True, pdf=True, academic=True)

        pilot = _pilot_mode()
        c1_verbose = not pilot
        scout_n = 5 if pilot else 30
        lib_n = 4 if pilot else 25
        prof_n = 5 if pilot else 30
        exec_budget = 600 if pilot else 1800

        cap_raw = os.getenv("PROPOSAL_CREW1_MAX_ITER", "").strip()
        if cap_raw.isdigit():
            cap = max(3, int(cap_raw))
            scout_n = min(scout_n, cap)
            lib_n = min(lib_n, cap)
            prof_n = min(prof_n, cap)

        scout = _make_agent(
            "academic_trend_scout",
            tools=research_tools,
            max_iter=scout_n,
            max_execution_time=exec_budget,
            verbose=c1_verbose,
        )
        librarian = _make_agent(
            "internal_context_librarian",
            tools=research_tools,
            max_iter=lib_n,
            max_execution_time=exec_budget,
            verbose=c1_verbose,
        )
        profiler = _make_agent(
            "institutional_profiler",
            tools=research_tools,
            max_iter=prof_n,
            max_execution_time=exec_budget,
            verbose=c1_verbose,
        )

        t_trend = Task(
            **_task_cfg("trend_analysis_task"),
            agent=scout,
            output_pydantic=AcademicGapBrief,
            output_file="output/crew1_01_academic_gap.json",
            guardrails=[_min_length_guardrail],
            callback=_on_task_complete,
        )
        t_res = Task(
            **_task_cfg("resource_profiling_task"),
            agent=librarian,
            output_pydantic=TeamCapabilityBrief,
            output_file="output/crew1_02_team_capability.json",
            guardrails=[_min_length_guardrail],
            callback=_on_task_complete,
        )
        t_prof = Task(
            **_task_cfg("professor_matching_task"),
            agent=profiler,
            output_pydantic=InstitutionalBrief,
            output_file="output/crew1_03_institutional.json",
            guardrails=[_min_length_guardrail],
            callback=_on_task_complete,
        )

        crew = _make_crew(
            [scout, librarian, profiler],
            [t_trend, t_res, t_prof],
            verbose=c1_verbose,
            output_log="output/crew1_log.json",
        )

        result = _kickoff_with_retries(
            crew,
            inputs={
                "available_papers": paper_inv,
                "team_documents": team_inv,
                "web_search_results": web_results,
            },
        )

        briefs = [_task_output_text(t) for t in result.tasks_output]
        self.state.ideation_briefs = "\n\n---\n\n".join(briefs)
        self._log_tokens("crew1", result)
        _persist_checkpoint(self, "after_crew1_ideation")
        print("\n  Crew 1 done.\n")

        # Programmatic novelty check on gap titles extracted from briefs
        novelty_ctx = _run_novelty_verification(self.state.ideation_briefs)
        if novelty_ctx:
            self.state.ideation_briefs += (
                "\n\n---\n\n=== AUTOMATED NOVELTY VERIFICATION ===\n" + novelty_ctx
            )

        return self.state.ideation_briefs

    @listen(trigger_ideation)
    def trigger_drafting(self) -> str:
        return self._run_drafting_crew()

    @listen(trigger_drafting)
    def run_review_loop(self) -> str:
        self._run_review()
        while not self.state.is_passed and self.state.loop_count < self.state.max_loops:
            self._run_drafting_crew()
            self._run_review()
        if not self.state.is_passed:
            print(f"\n  Max loops ({self.state.max_loops}) reached.\n")
        return self.state.proposal_drafts

    @listen(run_review_loop)
    def finalize(self) -> str:
        print(f"\n{'='*60}\n  FINAL STEP  Formatting Deliverables\n{'='*60}\n")

        fmt = _make_agent("deliverable_formatter", model=llm_premium, max_iter=20)

        t_prop = Task(
            **_task_cfg("proposal_writing_task"),
            agent=fmt,
            callback=_on_task_complete,
        )
        t_ppt = Task(
            **_task_cfg("presentation_outline_task"),
            agent=fmt,
            context=[t_prop],
            callback=_on_task_complete,
        )

        crew = _make_crew(
            [fmt],
            [t_prop, t_ppt],
            output_log="output/finalize_log.json",
        )
        result = _kickoff_with_retries(
            crew,
            inputs={
                "proposal_drafts": self.state.proposal_drafts,
                "ideation_briefs": self.state.ideation_briefs,
                "review_feedback": self.state.review_feedback,
            },
        )
        self._log_tokens("finalize", result)

        proposal_md = result.tasks_output[0].raw
        ppt_md = result.tasks_output[1].raw

        (OUTPUT_DIR / "final_proposal.md").write_text(proposal_md, encoding="utf-8")
        (OUTPUT_DIR / "presentation_slides.md").write_text(ppt_md, encoding="utf-8")

        status_hdr = "# PASSED" if self.state.is_passed else "# MAX ITERATIONS"
        (OUTPUT_DIR / "review_feedback.md").write_text(
            f"{status_hdr}\n\n{self.state.review_feedback}", encoding="utf-8"
        )
        (OUTPUT_DIR / "ideation_briefs.md").write_text(
            f"# Ideation Briefs\n\n{self.state.ideation_briefs}", encoding="utf-8"
        )

        try:
            from .pptx_builder import build_presentation

            _pptx = pptx_options_from_project(_TEMPLATE_VARS)
            build_presentation(str(OUTPUT_DIR), **_pptx)
        except Exception as exc:
            print(f"  [Warning] PPTX: {exc}")

        try:
            from .report_builder import build_execution_report

            build_execution_report(OUTPUT_DIR, _TEMPLATE_VARS)
        except Exception as exc:
            print(f"  [Warning] Execution report: {exc}")

        print(f"\n{'='*60}\n  ALL DELIVERABLES SAVED  ({self.state.loop_count} iters, "
              f"{'PASSED' if self.state.is_passed else 'BEST EFFORT'})\n{'='*60}\n")
        _persist_checkpoint(self, "after_finalize")
        return proposal_md


# ──────────────────────────────────────────────────────────────
# 10. Entry point
# ──────────────────────────────────────────────────────────────
def run_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Research proposal multi-agent flow")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Crew 1 only, tight tool/token limits (smoke test before long runs)",
    )
    args = parser.parse_args(argv)
    try:
        os.chdir(REPO_ROOT)
    except OSError as exc:
        print(f"  [warn] Could not chdir to {REPO_ROOT}: {exc}")
    _install_output_tee()
    if args.pilot:
        os.environ["PROPOSAL_PILOT"] = "1"
    _apply_pilot_tool_defaults()

    print("  Starting Research Proposal Flow...\n")
    flow = ResearchProposalFlow()
    if _env_truthy("PROPOSAL_FLOW_PLOT", False):
        try:
            flow.plot("research_proposal_flow")
        except Exception:
            pass
    try:
        if args.pilot:
            flow.trigger_ideation()
            print("\n  Pilot (--pilot) finished: Crew 1 only. Check output/ and flow_checkpoint.json")
        else:
            flow.kickoff()
            print("\n  Flow completed successfully.")
    except Exception:
        traceback.print_exc()
        print("\n  Flow failed — partial outputs may be in output/ folder.")
        sys.exit(1)


if __name__ == "__main__":
    run_cli()
