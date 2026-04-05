# Multi-Agent Research Proposal Generator (CrewAI)

An AI-powered pipeline that generates academic research proposals using multiple specialized agents. The system performs literature review, identifies research gaps, verifies novelty against real academic databases, drafts proposals, and produces PowerPoint presentations.

## Features

- **Multi-agent orchestration** via [CrewAI](https://github.com/crewAIInc/crewAI) Flows
- **7 academic search APIs** — PubMed, arXiv, Semantic Scholar, OpenAlex, Europe PMC, Crossref, and OpenAlex Author search
- **Per-API rate limiting** with thread-safe locks (respects each API's published limits)
- **Automatic novelty verification** — generates keyword queries from proposed topics and searches across 5 databases in parallel
- **Local PDF RAG** — indexes your reference papers and team documents via `PDFSearchTool`
- **Structured outputs** — Pydantic models enforce consistent agent responses
- **PPTX generation** — auto-creates presentations from a `.potx` template
- **Execution report** — markdown + PPTX summary of the entire pipeline

## Repository Layout

```
├── config/
│   ├── project.example.yaml    # template (committed) — copy to project.yaml
│   ├── agents.yaml             # agent role definitions
│   └── tasks.yaml              # task definitions
├── src/proposal_crew/          # Python package
│   ├── main.py                 # orchestrator (Flow, Crews, search logic)
│   ├── academic_search_tools.py # 7 API tools with rate limiting
│   ├── pptx_builder.py         # PowerPoint generation
│   ├── report_builder.py       # execution report generation
│   ├── project_config.py       # YAML config loader
│   ├── paths.py                # path constants
│   ├── embedding_config.py     # memory embedding setup
│   └── pilot_test.py           # preflight checks
├── papers/                     # your reference PDFs (gitignored)
├── team/                       # CVs, syllabi, meeting notes (gitignored)
├── output/                     # generated files (gitignored)
│   └── presentation_template.potx  # PPTX template (committed)
├── .env.example                # API key template
├── pyproject.toml
└── README.md
```

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/genai_healthcare_proposal.git
cd genai_healthcare_proposal
python -m venv .venv && source .venv/bin/activate
pip install -e ".[full]"

# 2. Configure
cp .env.example .env                              # add your API keys
cp config/project.example.yaml config/project.yaml # edit for your project

# 3. Add your documents
# Place reference PDFs in papers/
# Place team CVs, syllabi, meeting notes in team/

# 4. Preflight check
proposal-preflight

# 5. Run
proposal-crew              # full pipeline
proposal-crew --pilot      # Crew 1 only (quick test)
```

## API Keys

| Key | Required | Purpose | Get it at |
|-----|----------|---------|-----------|
| `GEMINI_API_KEY` | Yes | Primary LLM (Gemini 2.5 Flash) | [Google AI Studio](https://aistudio.google.com/) |
| `OPENAI_API_KEY` | Yes | CrewAI memory embeddings | [OpenAI](https://platform.openai.com/) |
| `PUBMED_API_KEY` | Recommended | PubMed: 10 req/s (vs 3 without) | [NCBI](https://www.ncbi.nlm.nih.gov/account/settings/) |
| `S2_API_KEY` | Recommended | Semantic Scholar: 1 req/s (vs throttled) | [S2 API](https://www.semanticscholar.org/product/api#api-key) |
| `SERPER_API_KEY` | Optional | General web search | [Serper](https://serper.dev/) |

## Pipeline Flow

```
Pre-search (advisor lookup)
    │  OpenAlex Author → understand advisor expertise
    ▼
Crew 1 — Ideation & Context
    │  3 agents: trend scout, team profiler, professor matcher
    │  Local PDFs + advisor context → 3-5 research gap proposals
    ▼
Novelty Verification (automatic)
    │  Each gap × 5 keyword queries × 5 APIs = ~75 parallel searches
    │  PubMed, arXiv, OpenAlex, Europe PMC, Semantic Scholar
    ▼
Crew 2 — Drafting
    │  Proposal architect writes full proposal from verified gaps
    ▼
Crew 3 — Review
    │  Reviewer evaluates and provides feedback
    ▼
Crew 4 — Finalization
    │  Formatter produces final Markdown + PPTX + execution report
```

## Configuration

Edit `config/project.yaml` (copied from `project.example.yaml`):

- **domain** — your research area (e.g., "AI/ML applied to healthcare")
- **advisors** — faculty names and research areas (used for author search)
- **team_members_for_tasks** — team member names
- **deadline_date** — project milestone date
- **pptx_template_path** — custom PowerPoint template path

## Environment Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `PROPOSAL_PILOT` | off | Run Crew 1 only |
| `PROPOSAL_CREW_MEMORY` | `False` | Enable CrewAI shared memory |
| `PROPOSAL_TOOL_PAGE_SIZE` | `20` | Papers per API query |
| `PROPOSAL_TOOL_ABSTRACT_CHARS` | `220` | Abstract truncation length |
| `PROPOSAL_PPTX_TEMPLATE` | — | Override PPTX template path |

## Output Files

After a successful run, `output/` contains:

| File | Description |
|------|-------------|
| `final_proposal.md` | Full research proposal |
| `presentation.pptx` | PowerPoint presentation |
| `presentation_slides.md` | Slide content in Markdown |
| `ideation_briefs.md` | Research gap analysis + novelty verification |
| `review_feedback.md` | Reviewer comments |
| `execution_report.md` | Pipeline execution summary |
| `execution_report.pptx` | Execution summary as PPTX |
| `crew*_log.json` | Detailed agent execution logs |

## License

MIT — see [LICENSE](LICENSE).
