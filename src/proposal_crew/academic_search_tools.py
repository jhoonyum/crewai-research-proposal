"""
Academic search tools for CrewAI agents.

All APIs are free (no keys required):
  PubMed · arXiv · Semantic Scholar · OpenAlex · Crossref · Europe PMC

Token budget (env, no model change):
  PROPOSAL_TOOL_PAGE_SIZE   — hits per query (default 12; pilot: 5)
  PROPOSAL_TOOL_ABSTRACT_CHARS — abstract clip length (default 220)
  PROPOSAL_TOOL_OMIT_ABSTRACT  — if "1", skip abstracts (title/meta only)
"""

from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Any

import httpx
from crewai.tools import tool


@lru_cache
def _tool_page_size() -> int:
    return max(3, min(25, int(os.getenv("PROPOSAL_TOOL_PAGE_SIZE", "20"))))


@lru_cache
def _abstract_limit() -> int:
    return max(0, min(800, int(os.getenv("PROPOSAL_TOOL_ABSTRACT_CHARS", "220"))))


@lru_cache
def _omit_abstract() -> bool:
    return os.getenv("PROPOSAL_TOOL_OMIT_ABSTRACT", "").lower() in ("1", "true", "yes")


def refresh_tool_env_cache() -> None:
    """Call after changing PROPOSAL_TOOL_* env vars (e.g. pilot mode)."""
    _tool_page_size.cache_clear()
    _abstract_limit.cache_clear()
    _omit_abstract.cache_clear()


_CLIENT = httpx.Client(
    headers={"User-Agent": "CrewAI-HealthcareResearch/1.0 (mailto:research@example.com)"},
    timeout=45.0,
    follow_redirects=True,
)

# ── Per-API rate-limit locks ──
# Ensures that concurrent threads respect each API's rate limit.
import threading

@lru_cache
def _pubmed_api_key() -> str:
    """Return PUBMED_API_KEY only if it looks valid (32-36 hex chars)."""
    key = os.getenv("PUBMED_API_KEY", "").strip()
    if key and 32 <= len(key) <= 40 and all(c in "0123456789abcdefABCDEF" for c in key):
        return key
    if key:
        import sys
        print(f"  [WARN] PUBMED_API_KEY ({len(key)} chars) looks invalid — ignoring. "
              f"Get a valid key at https://www.ncbi.nlm.nih.gov/account/settings/",
              file=sys.stderr)
    return ""

def _s2_api_key() -> str:
    return os.getenv("S2_API_KEY", "") or os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")

_API_LOCKS: dict[str, threading.Lock] = {
    "pubmed": threading.Lock(),
    "semantic_scholar": threading.Lock(),
    "arxiv": threading.Lock(),
    "openalex": threading.Lock(),
    "europe_pmc": threading.Lock(),
}
_API_MIN_INTERVAL: dict[str, float] = {
    "pubmed": 0.12 if _pubmed_api_key() else 0.35,   # key → 10/s, no key → 3/s
    "semantic_scholar": 3.2 if not _s2_api_key() else 1.0,  # no key → ~19/min (safe for 100/5min)
    "arxiv": 3.0,                                      # official: 1 every 3s
    "openalex": 0.11,                                  # generous: ~10/s (polite pool)
    "europe_pmc": 0.2,                                 # ~5/s
}
_API_LAST_CALL: dict[str, float] = {k: 0.0 for k in _API_LOCKS}


def _throttled_get(
    api_name: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    retries: int = 3,
    backoff: float = 3.0,
    rate_limit_retries: int | None = None,
    extra_headers: dict[str, str] | None = None,
) -> httpx.Response:
    """Like _get but enforces per-API rate limit via locks."""
    lock = _API_LOCKS.get(api_name)
    interval = _API_MIN_INTERVAL.get(api_name, 0.2)
    if lock:
        with lock:
            elapsed = time.time() - _API_LAST_CALL.get(api_name, 0)
            if elapsed < interval:
                time.sleep(interval - elapsed)
            _API_LAST_CALL[api_name] = time.time()
    if extra_headers:
        headers = {**_CLIENT.headers, **extra_headers}
    else:
        headers = dict(_CLIENT.headers)
    rl_cap = rate_limit_retries if rate_limit_retries is not None else retries
    for attempt in range(retries):
        try:
            resp = _CLIENT.get(url, params=params, headers=headers)
            if resp.status_code == 429 and attempt < retries - 1:
                delay = min(backoff * (2 ** attempt), 60.0)
                if lock:
                    with lock:
                        time.sleep(delay)
                        _API_LAST_CALL[api_name] = time.time()
                else:
                    time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429 and attempt < rl_cap - 1:
                delay = min(backoff * (2 ** attempt), 60.0)
                time.sleep(delay)
                continue
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
                continue
            raise
    raise httpx.HTTPError(f"Failed after {retries} attempts: {url}")


def _get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    retries: int = 3,
    backoff: float = 3.0,
    rate_limit_retries: int | None = None,
) -> httpx.Response:
    """HTTP GET with retries. For strict APIs (e.g. Semantic Scholar), pass rate_limit_retries."""
    rl_cap = rate_limit_retries if rate_limit_retries is not None else retries
    for attempt in range(retries):
        try:
            resp = _CLIENT.get(url, params=params)
            if resp.status_code == 429 and attempt < retries - 1:
                delay = min(backoff * (2**attempt), 60.0)
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429 and attempt < rl_cap - 1:
                delay = min(backoff * (2**attempt), 60.0)
                time.sleep(delay)
                continue
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
                continue
            raise
    raise httpx.HTTPError(f"Failed after {retries} attempts: {url}")


def _trunc(text: str, limit: int | None = None) -> str:
    lim = limit if limit is not None else _abstract_limit()
    if lim <= 0:
        return ""
    return f"{text[:lim]}..." if len(text) > lim else text


def _fmt(title: str, authors: str, meta: str, url: str, abstract: str) -> str:
    parts = [f"**{title}**", f"  Authors: {authors}", f"  {meta}"]
    if url:
        parts.append(f"  URL: {url}")
    if abstract and not _omit_abstract():
        parts.append(f"  Abstract: {_trunc(abstract)}")
    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════
# 1. PubMed
# ═══════════════════════════════════════════════════════════════

@tool("PubMed Search")
def pubmed_search(query: str) -> str:
    """Search PubMed for biomedical / healthcare papers (compact rows).

    Args:
        query: e.g. 'machine learning radiology fairness bias'
    """
    try:
        search_params: dict[str, Any] = {
            "db": "pubmed", "term": query, "retmax": _tool_page_size(),
            "sort": "relevance", "retmode": "json",
        }
        pk = _pubmed_api_key()
        if pk:
            search_params["api_key"] = pk

        r = _throttled_get("pubmed",
                           "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                           params=search_params)
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return f"No PubMed results for: {query}"

        fetch_params: dict[str, Any] = {
            "db": "pubmed", "id": ",".join(ids), "retmode": "xml",
        }
        if pk:
            fetch_params["api_key"] = pk

        r2 = _throttled_get("pubmed",
                            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                            params=fetch_params)
        root = ET.fromstring(r2.text)

        items: list[str] = []
        for art in root.findall(".//PubmedArticle"):
            title = (art.findtext(".//ArticleTitle") or "N/A").strip()
            auths = [f"{a.findtext('LastName', '')} {a.findtext('Initials', '')}".strip()
                     for a in art.findall(".//Author")[:4]]
            if len(art.findall(".//Author")) > 4:
                auths.append("et al.")
            year = art.findtext(".//PubDate/Year") or "N/A"
            journal = art.findtext(".//Journal/Title") or "N/A"
            ab_el = art.find(".//AbstractText")
            abstract = (ab_el.text or "") if ab_el is not None else ""
            pmid = art.findtext(".//PMID") or ""
            url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
            items.append(_fmt(title, ", ".join(auths) or "N/A",
                              f"Year: {year} | Journal: {journal}", url, abstract))

        return f"PubMed: '{query}' — {len(items)} papers\n\n" + "\n---\n".join(items)
    except Exception as exc:
        return f"PubMed error: {exc}"


# ═══════════════════════════════════════════════════════════════
# 2. arXiv
# ═══════════════════════════════════════════════════════════════

@tool("arXiv Search")
def arxiv_search(query: str) -> str:
    """Search arXiv for AI / ML / Data Science preprints (up to 20).

    Args:
        query: e.g. 'healthcare AI evaluation framework fairness'
    """
    try:
        r = _throttled_get("arxiv", "http://export.arxiv.org/api/query",
                           params={"search_query": f"all:{query}", "start": 0,
                                   "max_results": _tool_page_size(), "sortBy": "relevance",
                                   "sortOrder": "descending"})
        ns = {"a": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(r.text)
        entries = root.findall("a:entry", ns)
        if not entries:
            return f"No arXiv results for: {query}"

        items: list[str] = []
        for e in entries:
            title = (e.findtext("a:title", "N/A", ns) or "").replace("\n", " ").strip()
            auths = [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)[:4]]
            if len(e.findall("a:author", ns)) > 4:
                auths.append("et al.")
            pub = (e.findtext("a:published", "", ns) or "")[:10]
            summary = (e.findtext("a:summary", "", ns) or "").replace("\n", " ").strip()
            link = e.findtext("a:id", "", ns)
            cats = [c.get("term", "") for c in e.findall("a:category", ns)][:3]
            items.append(_fmt(title, ", ".join(auths) or "N/A",
                              f"Published: {pub} | Categories: {', '.join(cats)}", link, summary))

        return f"arXiv: '{query}' — {len(items)} papers\n\n" + "\n---\n".join(items)
    except Exception as exc:
        return f"arXiv error: {exc}"


# ═══════════════════════════════════════════════════════════════
# 3. Semantic Scholar
# ═══════════════════════════════════════════════════════════════

@tool("Semantic Scholar Search")
def semantic_scholar_search(query: str) -> str:
    """Search Semantic Scholar across all disciplines (up to 20, with citation counts).

    Args:
        query: e.g. 'explainable AI clinical decision support'
    """
    try:
        s2_headers: dict[str, str] | None = None
        s2k = _s2_api_key()
        if s2k:
            s2_headers = {"x-api-key": s2k}
        r = _throttled_get(
            "semantic_scholar",
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": query, "limit": _tool_page_size(),
                    "fields": "title,authors,year,abstract,citationCount,url,venue"},
            retries=4,
            backoff=5.0,
            rate_limit_retries=4,
            extra_headers=s2_headers,
        )
        papers = r.json().get("data", [])
        if not papers:
            return f"No Semantic Scholar results for: {query}"

        items: list[str] = []
        for p in papers:
            title = p.get("title", "N/A")
            auths = [a.get("name", "") for a in (p.get("authors") or [])[:4]]
            if len(p.get("authors") or []) > 4:
                auths.append("et al.")
            year = p.get("year", "N/A")
            venue = p.get("venue") or "N/A"
            cites = p.get("citationCount", 0)
            items.append(_fmt(title, ", ".join(auths) or "N/A",
                              f"Year: {year} | Venue: {venue} | Citations: {cites}",
                              p.get("url", ""), p.get("abstract") or ""))

        return f"Semantic Scholar: '{query}' — {len(items)} papers\n\n" + "\n---\n".join(items)
    except Exception as exc:
        return f"Semantic Scholar error: {exc}"


# ═══════════════════════════════════════════════════════════════
# 4. OpenAlex
# ═══════════════════════════════════════════════════════════════

def _work_matches_keywords(work: dict, topic_keywords: str) -> bool:
    """True if all significant topic tokens appear in title or abstract (strict AND)."""
    q = topic_keywords.strip().lower()
    if not q:
        return True
    tokens = [t for t in q.replace(",", " ").split() if len(t) > 2]
    if not tokens:
        return True
    title = (work.get("title") or "").lower()
    inv = work.get("abstract_inverted_index") or {}
    blob = f"{title} {' '.join(inv.keys()).lower()}"
    return all(t in blob for t in tokens)


def _work_matches_keywords_lenient(work: dict, topic_keywords: str) -> bool:
    """True if at least half of topic tokens appear (synonyms like MR vs MRI)."""
    q = topic_keywords.strip().lower()
    if not q:
        return True
    tokens = [t for t in q.replace(",", " ").split() if len(t) > 2]
    if not tokens:
        return True
    title = (work.get("title") or "").lower()
    inv = work.get("abstract_inverted_index") or {}
    blob = f"{title} {' '.join(inv.keys()).lower()}"
    hits = sum(1 for t in tokens if t in blob)
    need = max(1, (len(tokens) + 1) // 2)
    return hits >= need


def _openalex_abstract(inv_idx: dict[str, list[int]] | None, limit: int | None = None) -> str:
    lim = limit if limit is not None else max(20, _abstract_limit() // 4)
    if not inv_idx:
        return ""
    pairs = sorted(((pos, w) for w, positions in inv_idx.items() for pos in positions))
    text = " ".join(w for _, w in pairs[:lim])
    return f"{text}..." if len(pairs) > lim else text


def _fmt_openalex_works(works: list[dict], header: str) -> str:
    if not works:
        return f"No OpenAlex works for: {header}"
    items: list[str] = []
    for w in works:
        title = w.get("title", "N/A")
        auths = [(a.get("author") or {}).get("display_name", "")
                 for a in (w.get("authorships") or [])[:4]]
        if len(w.get("authorships") or []) > 4:
            auths.append("et al.")
        year = w.get("publication_year", "N/A")
        cites = w.get("cited_by_count", 0)
        loc = w.get("primary_location") or {}
        source = (loc.get("source") or {}).get("display_name", "N/A")
        oa = w.get("open_access") or {}
        link = oa.get("oa_url") or w.get("id", "")
        abstract = _openalex_abstract(w.get("abstract_inverted_index"))
        items.append(_fmt(title, ", ".join(filter(None, auths)) or "N/A",
                          f"Year: {year} | Source: {source} | Citations: {cites}",
                          link, abstract))
    return f"{header} — {len(items)} papers\n\n" + "\n---\n".join(items)


_OA_WORK_FIELDS = ("id,title,authorships,publication_year,cited_by_count,"
                    "primary_location,open_access,abstract_inverted_index")


@tool("OpenAlex Search")
def openalex_search(query: str) -> str:
    """Search OpenAlex (250M+ scholarly works, all fields). Up to 20 results.

    Args:
        query: e.g. 'AI fairness radiology evaluation'
    """
    try:
        r = _throttled_get("openalex", "https://api.openalex.org/works",
                           params={"search": query, "per_page": _tool_page_size(),
                                   "sort": "relevance_score:desc", "select": _OA_WORK_FIELDS})
        works = r.json().get("results", [])
        return _fmt_openalex_works(works, f"OpenAlex: '{query}'")
    except Exception as exc:
        return f"OpenAlex error: {exc}"


def _openalex_entity_id(endpoint: str, name: str) -> tuple[str, str]:
    """Resolve an author / institution name to its OpenAlex short ID (first hit)."""
    r = _throttled_get("openalex", f"https://api.openalex.org/{endpoint}",
                       params={"search": name, "per_page": 3})
    results = r.json().get("results", [])
    if not results:
        return "", name
    best = results[0]
    eid = (best.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
    display = best.get("display_name", name)
    return eid, display


def _openalex_author_name_match_score(display_name: str, query: str) -> int:
    """How many significant tokens from query appear in display_name (disambiguates homonyms)."""
    disp = display_name.lower()
    toks = [t.lower() for t in query.replace(".", " ").split() if len(t) > 2]
    return sum(1 for t in toks if t in disp)


def _openalex_author_candidates(author_name: str, *, per_page: int = 8) -> list[tuple[str, str]]:
    """OpenAlex author search hits as (short_id, display_name), best name match then prominence."""
    r = _throttled_get(
        "openalex",
        "https://api.openalex.org/authors",
        params={"search": author_name, "per_page": max(3, min(per_page, 25))},
    )
    rows: list[tuple[tuple[int, int], str, str]] = []
    for row in r.json().get("results", []) or []:
        aid = (row.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
        if not aid:
            continue
        disp = row.get("display_name") or author_name
        wc = int(row.get("works_count") or 0)
        nm = _openalex_author_name_match_score(disp, author_name)
        rows.append(((nm, wc), aid, disp))
    rows.sort(key=lambda t: t[0], reverse=True)
    return [(aid, disp) for _, aid, disp in rows]


def _openalex_recent_works_by_author(aid: str, *, fetch_n: int, want: int) -> list[dict]:
    """Recent works for author id (no free-text search)."""
    r = _throttled_get(
        "openalex",
        "https://api.openalex.org/works",
        params={
            "filter": f"authorships.author.id:{aid}",
            "per_page": fetch_n,
            "sort": "publication_date:desc",
            "select": _OA_WORK_FIELDS,
        },
    )
    pool = r.json().get("results") or []
    return pool[:want]


@tool("OpenAlex Author Papers")
def openalex_author_papers(author_name: str, topic_keywords: str) -> str:
    """Find recent papers by a scholar (e.g. 'Yoshua Bengio') + topic filter.

    Args:
        author_name: Full name as published.
        topic_keywords: Narrowing terms (e.g. 'MRI prostate radiology AI').
    """
    try:
        author_name = (author_name or "").strip()
        candidates = _openalex_author_candidates(author_name)
        if not candidates:
            return f"No OpenAlex author match for: {author_name}"
        tried: list[str] = []
        want = _tool_page_size()
        fetch_n = min(50, max(want * 4, 20))
        topic = (topic_keywords or "").strip()
        for aid, display in candidates:
            tried.append(display)
            params: dict[str, Any] = {
                "filter": f"authorships.author.id:{aid}",
                "per_page": fetch_n,
                "sort": "publication_date:desc",
                "select": _OA_WORK_FIELDS,
            }
            if topic:
                params["search"] = topic
            r = _throttled_get("openalex", "https://api.openalex.org/works", params=params)
            works = r.json().get("results") or []
            if topic:
                filtered = [w for w in works if _work_matches_keywords_lenient(w, topic)]
                if filtered:
                    works = filtered
                elif not works:
                    r2 = _throttled_get(
                        "openalex",
                        "https://api.openalex.org/works",
                        params={
                            "filter": f"authorships.author.id:{aid}",
                            "per_page": fetch_n,
                            "sort": "publication_date:desc",
                            "select": _OA_WORK_FIELDS,
                        },
                    )
                    pool = r2.json().get("results") or []
                    filtered2 = [w for w in pool if _work_matches_keywords_lenient(w, topic)]
                    works = filtered2 or pool
                else:
                    # Search returned rows but none passed keyword filter — still use hits
                    # (OpenAlex already ranked by query relevance).
                    pass
            works = works[:want]
            if works:
                return _fmt_openalex_works(
                    works,
                    f"OpenAlex author '{display}' + '{topic_keywords}' "
                    f"(matched among {len(candidates)} name candidates)",
                )
        # Best name match: show recent works even if topic filter matched nothing.
        best_aid, best_disp = candidates[0]
        if _openalex_author_name_match_score(best_disp, author_name) >= 1:
            recent = _openalex_recent_works_by_author(best_aid, fetch_n=fetch_n, want=want)
            if recent:
                note = (
                    f"(recent works; topic {topic_keywords!r} did not narrow results — "
                    f"same author as in OpenAlex / Google Scholar)"
                )
                return _fmt_openalex_works(
                    recent,
                    f"OpenAlex author '{best_disp}' {note}",
                )
        return (
            f"No OpenAlex works for: {author_name!r} + {topic_keywords!r} "
            f"after trying {len(candidates)} author disambiguation candidate(s): "
            f"{', '.join(tried[:5])}"
        )
    except Exception as exc:
        return f"OpenAlex author error: {exc}"


@tool("OpenAlex Institution Papers")
def openalex_institution_papers(institution_name: str, topic_keywords: str) -> str:
    """Find papers from a university (e.g. 'Stanford University') + topic.

    Args:
        institution_name: University name.
        topic_keywords: e.g. 'machine learning healthcare radiology'.
    """
    try:
        iid, display = _openalex_entity_id("institutions", institution_name)
        if not iid:
            return f"No OpenAlex institution match for: {institution_name}"
        r = _throttled_get("openalex", "https://api.openalex.org/works",
                           params={"filter": f"institutions.id:{iid}",
                                   "search": topic_keywords or " ",
                                   "per_page": _tool_page_size(), "sort": "publication_date:desc"})
        return _fmt_openalex_works(
            r.json().get("results", []),
            f"OpenAlex institution '{display}' + '{topic_keywords}'")
    except Exception as exc:
        return f"OpenAlex institution error: {exc}"


# ═══════════════════════════════════════════════════════════════
# 5. Crossref
# ═══════════════════════════════════════════════════════════════

@tool("Crossref Search")
def crossref_search(query: str) -> str:
    """Search Crossref (150M+ DOI-registered articles). Up to 20 results.

    Args:
        query: e.g. 'bias fairness machine learning healthcare'
    """
    try:
        r = _throttled_get("openalex", "https://api.crossref.org/works",
                           params={"query": query, "rows": _tool_page_size(), "sort": "relevance",
                                   "select": "DOI,title,author,published-print,published-online,"
                                             "container-title,is-referenced-by-count,URL,abstract"})
        cr_items = r.json().get("message", {}).get("items", [])
        if not cr_items:
            return f"No Crossref results for: {query}"

        items: list[str] = []
        for it in cr_items:
            title = (it.get("title") or ["N/A"])[0]
            auths = [f"{a.get('family', '')} {a.get('given', '')}".strip()
                     for a in (it.get("author") or [])[:4]]
            if len(it.get("author") or []) > 4:
                auths.append("et al.")
            pub = it.get("published-print") or it.get("published-online") or {}
            dp = (pub.get("date-parts") or [[]])[0]
            year = dp[0] if dp else "N/A"
            journal = (it.get("container-title") or ["N/A"])[0]
            cites = it.get("is-referenced-by-count", 0)
            doi = it.get("DOI", "")
            abstract = (it.get("abstract") or "").replace("<jats:p>", "").replace("</jats:p>", "")
            abstract = abstract.replace("<jats:italic>", "").replace("</jats:italic>", "")
            items.append(_fmt(title, ", ".join(auths) or "N/A",
                              f"Year: {year} | Journal: {journal} | Citations: {cites}",
                              f"https://doi.org/{doi}" if doi else "", abstract))

        return f"Crossref: '{query}' — {len(items)} papers\n\n" + "\n---\n".join(items)
    except Exception as exc:
        return f"Crossref error: {exc}"


# ═══════════════════════════════════════════════════════════════
# 6. Europe PMC
# ═══════════════════════════════════════════════════════════════

@tool("Europe PMC Search")
def europe_pmc_search(query: str) -> str:
    """Search Europe PMC (47M+ biomedical + bioRxiv/medRxiv preprints). Up to 20.

    Args:
        query: e.g. 'radiology AI fairness evaluation preprint'
    """
    try:
        r = _throttled_get("europe_pmc",
                           "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                           params={"query": query, "format": "json", "pageSize": _tool_page_size()})
        epmc_items = r.json().get("resultList", {}).get("result", [])
        if not epmc_items:
            return f"No Europe PMC results for: {query}"

        items: list[str] = []
        for it in epmc_items:
            title = it.get("title", "N/A")
            auths = _trunc(it.get("authorString", "N/A"), 120)
            year = it.get("pubYear", "N/A")
            journal = it.get("journalTitle") or "N/A"
            source = it.get("source", "")
            pmcid = it.get("pmcid", "")
            pmid = it.get("pmid", "")
            doi = it.get("doi", "")
            if pmcid:
                link = f"https://europepmc.org/article/PMC/{pmcid}"
            elif pmid:
                link = f"https://europepmc.org/article/MED/{pmid}"
            elif doi:
                link = f"https://doi.org/{doi}"
            else:
                link = ""
            is_preprint = "PPR" in (it.get("id", "") + source)
            tag = " [PREPRINT]" if is_preprint else ""
            items.append(_fmt(f"{title}{tag}", auths,
                              f"Year: {year} | Journal: {journal} | Source: {source}",
                              link, it.get("abstractText") or ""))

        return f"Europe PMC: '{query}' — {len(items)} papers\n\n" + "\n---\n".join(items)
    except Exception as exc:
        return f"Europe PMC error: {exc}"
