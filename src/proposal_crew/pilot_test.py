"""
Pilot test — validates every dependency, API key, tool, and LLM connection
before committing to a multi-hour full run.

Install: ``pip install -e ".[full]"`` from repo root if you rely on non-OpenAI
memory embeddings (see README optional extras).

Usage:  proposal-preflight   |   python -m proposal_crew.pilot_test
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)


def _ok(label: str) -> None:
    print(f"  [OK]   {label}")


def _fail(label: str, err: Exception) -> None:
    print(f"  [FAIL] {label}: {err}")


def _warn(label: str, msg: str) -> None:
    print(f"  [WARN] {label}: {msg}")


def check_env_keys() -> bool:
    """Verify required API keys are set."""
    print("\n── Environment ──")
    ok = True
    for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "SERPER_API_KEY"):
        val = os.getenv(key)
        if val and len(val) > 5:
            _ok(f"{key} is set ({len(val)} chars)")
        else:
            _warn(key, "not set or too short")
            if key == "GEMINI_API_KEY":
                ok = False
    return ok


def check_packages() -> bool:
    """Import every required package."""
    print("\n── Packages ──")
    ok = True
    for pkg in ("crewai", "crewai_tools", "pydantic", "yaml", "httpx", "pptx", "dotenv"):
        try:
            __import__(pkg)
            _ok(pkg)
        except ImportError as e:
            _fail(pkg, e)
            ok = False
    return ok


def check_memory_embedding() -> bool:
    """Same embedder spec as main.py — must succeed for Crew memory=True."""
    print("\n── Crew memory embedding (OpenAI / Google / local) ──")
    try:
        from crewai.rag.embeddings.factory import build_embedder

        from proposal_crew.embedding_config import crew_embedder_spec

        spec = crew_embedder_spec()
        emb = build_embedder(spec)
        vec = emb(["CrewAI memory embedding health check"])
        dim = len(vec[0]) if vec else 0
        _ok(f"embedder={spec['provider']}  dim={dim}")
        return True
    except Exception as e:
        _fail("Memory embedding", e)
        return False


def check_llm() -> bool:
    """Fire a tiny LLM call to both models."""
    print("\n── LLM connectivity ──")
    from crewai import LLM

    ok = True
    for model_name in ("gemini/gemini-2.5-flash", "gemini/gemini-2.5-pro"):
        try:
            llm = LLM(model=model_name, temperature=0.1, max_tokens=50,
                       timeout=60, max_retries=2)
            resp = llm.call([{"role": "user", "content": "Say OK"}])
            if resp and len(str(resp)) > 0:
                _ok(f"{model_name} responded ({len(str(resp))} chars)")
            else:
                _fail(model_name, Exception("empty response"))
                ok = False
        except Exception as e:
            _fail(model_name, e)
            ok = False
    return ok


def check_academic_tools() -> bool:
    """Quick health-check each academic API with a tiny query."""
    print("\n── Academic search tools ──")
    from proposal_crew.paths import REPO_ROOT
    from proposal_crew.project_config import build_template_vars

    from proposal_crew.academic_search_tools import (
        pubmed_search, arxiv_search, semantic_scholar_search,
        openalex_search, crossref_search, europe_pmc_search,
        openalex_author_papers, openalex_institution_papers,
    )

    cfg_dir = REPO_ROOT / "config"
    pv = build_template_vars(cfg_dir)

    tools = [
        ("PubMed", pubmed_search, {"query": "AI radiology"}),
        ("arXiv", arxiv_search, {"query": "healthcare ML"}),
        ("Semantic Scholar", semantic_scholar_search, {"query": "clinical NLP"}),
        ("OpenAlex", openalex_search, {"query": "EHR machine learning"}),
        ("Crossref", crossref_search, {"query": "radiology bias"}),
        ("Europe PMC", europe_pmc_search, {"query": "medical imaging AI"}),
        ("OA Author", openalex_author_papers, {
            "author_name": pv.get("pilot_openalex_author_name", "Yoshua Bengio"),
            "topic_keywords": pv.get("pilot_openalex_author_keywords", "deep learning"),
        }),
        ("OA Institution", openalex_institution_papers, {
            "institution_name": pv.get(
                "pilot_openalex_institution_name", "University of Montreal"
            ),
            "topic_keywords": pv.get(
                "pilot_openalex_institution_keywords", "machine learning"
            ),
        }),
    ]

    ok = True
    for name, fn, kwargs in tools:
        try:
            result = fn.run(**kwargs)
            has_results = "error" not in result.lower()[:50]
            papers_count = result.count("**") // 2
            if has_results:
                _ok(f"{name}: {papers_count} papers")
            else:
                _warn(name, result[:120])
            time.sleep(0.5)
        except Exception as e:
            _fail(name, e)
            ok = False
    return ok


def check_pdf_tool() -> bool:
    """Verify PDFSearchTool can initialise."""
    print("\n── PDF tool ──")
    try:
        from crewai_tools import PDFSearchTool
        tool = PDFSearchTool()
        _ok("PDFSearchTool initialised")
        return True
    except Exception as e:
        _fail("PDFSearchTool", e)
        return False


def check_project_files() -> bool:
    """Verify required project files exist."""
    from proposal_crew.paths import REPO_ROOT

    print("\n── Project files ──")
    root = REPO_ROOT
    required = [
        root / "config" / "agents.yaml",
        root / "config" / "tasks.yaml",
        root / "config" / "project.example.yaml",
        root / "src" / "proposal_crew" / "main.py",
        root / "src" / "proposal_crew" / "academic_search_tools.py",
        root / "src" / "proposal_crew" / "embedding_config.py",
        root / "src" / "proposal_crew" / "project_config.py",
        root / "src" / "proposal_crew" / "pptx_builder.py",
    ]
    ok = True
    for p in required:
        if p.exists():
            _ok(str(p.relative_to(root)))
        else:
            _fail(str(p.relative_to(root)), FileNotFoundError("missing"))
            ok = False

    for folder, label in [(root / "papers", "papers"), (root / "team", "team")]:
        pdfs = list(folder.rglob("*.pdf")) if folder.is_dir() else []
        _ok(f"{label}/ — {len(pdfs)} PDFs") if pdfs else _warn(label, "no PDFs found")

    tmpl = Path.home() / "Downloads" / "template.pptx"
    if tmpl.exists():
        _ok(f"PPTX template: {tmpl}")
    else:
        _warn("PPTX template", f"optional {tmpl} — blank deck if missing")

    return ok


def check_mini_crew() -> bool:
    """Run a 1-agent, 1-task crew with memory=True (matches main.py)."""
    print("\n── Mini crew smoke test (memory + embedder) ──")
    try:
        from crewai import LLM, Agent, Task, Crew, Process

        from proposal_crew.embedding_config import crew_embedder_spec

        llm = LLM(model="gemini/gemini-2.5-flash", temperature=0.1,
                   max_tokens=100, timeout=60, max_retries=2)

        agent = Agent(
            role="Test Agent",
            goal="Confirm the CrewAI pipeline works end to end.",
            backstory="You are a QA agent.",
            llm=llm,
            max_iter=3,
            verbose=False,
            respect_context_window=True,
        )
        task = Task(
            description="Say 'Pilot test passed' in one sentence.",
            expected_output="A single sentence confirming success.",
            agent=agent,
        )
        crew = Crew(
            agents=[agent], tasks=[task],
            process=Process.sequential, verbose=False,
            memory=True,
            embedder=crew_embedder_spec(),
        )
        result = crew.kickoff()
        _ok(f"Mini crew result: {result.raw[:80]}")
        usage = result.token_usage
        if usage:
            print(f"         Token usage: {dict(usage)}")
        return True
    except Exception as e:
        _fail("Mini crew", e)
        return False


def main() -> None:
    print("=" * 60)
    print("  PILOT TEST — Pre-flight checks")
    print("=" * 60)

    from proposal_crew.paths import REPO_ROOT

    try:
        os.chdir(REPO_ROOT)
    except OSError as exc:
        _warn("chdir", f"{REPO_ROOT}: {exc}")

    results: dict[str, bool] = {}
    results["env"] = check_env_keys()
    results["packages"] = check_packages()
    results["files"] = check_project_files()

    if not results["packages"]:
        print("\n  ABORT: missing packages. Install them first.")
        sys.exit(1)

    results["llm"] = check_llm()
    if not results["llm"]:
        print("\n  ABORT: LLM connections failed. Check API keys.")
        sys.exit(1)

    results["embedding"] = check_memory_embedding()
    if not results["embedding"]:
        print("\n  ABORT: Memory embedding failed. Options:")
        print("         • OPENAI_API_KEY  (default auto embedder), or")
        print("         pip install -e '.[embed-google]' + GEMINI_API_KEY, or")
        print("         pip install -e '.[embed-local]' for offline CPU embeddings.")
        sys.exit(1)

    results["academic"] = check_academic_tools()
    results["pdf"] = check_pdf_tool()
    results["crew"] = check_mini_crew()

    print(f"\n{'='*60}")
    print("  RESULTS")
    print(f"{'='*60}")
    all_ok = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name:12s} {status}")
        if not passed:
            all_ok = False

    if all_ok:
        print("\n  All checks passed. Safe to run the full flow.")
        print("  Command:  python -m proposal_crew\n")
    else:
        print("\n  Some checks failed. Fix issues above before running.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
