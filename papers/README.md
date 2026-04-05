# Reference Papers

Place PDF files here for the agents to read via `PDFSearchTool` (RAG).

All `*.pdf` files in this directory are **gitignored** — they stay local only.

## Naming convention

```
ref-<domain>-<short-description>.pdf
```

Examples:
```
ref-mri-physics-informed-autoencoder-prostate.pdf
ref-ehr-text-to-sql-benchmark.pdf
ref-econ-demand-estimation-hortacsu-2023.pdf
ref-nlp-attention-is-all-you-need-vaswani-2017.pdf
```

## What the agents do with these

- **Crew 1** indexes all PDFs here and in `team/` to ground its literature review.
- Papers found via web search APIs (PubMed, arXiv, Semantic Scholar, etc.) are
  fetched at runtime and do NOT need to be placed here.
