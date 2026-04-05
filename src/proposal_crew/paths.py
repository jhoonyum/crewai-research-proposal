"""Repository-root paths (package lives in src/proposal_crew/)."""

from __future__ import annotations

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_SRC_DIR = _PACKAGE_DIR.parent
# Always absolute so Task output_file / PDF tools never write under package cwd by mistake.
REPO_ROOT = _SRC_DIR.parent.resolve()
CONFIG_DIR = REPO_ROOT / "config"
OUTPUT_DIR = (REPO_ROOT / "output").resolve()
PAPERS_DIR = (REPO_ROOT / "papers").resolve()
TEAM_DIR = (REPO_ROOT / "team").resolve()
