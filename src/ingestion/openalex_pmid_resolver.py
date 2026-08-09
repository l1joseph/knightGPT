"""Resolve a PubMed ID to a DOI via the OpenAlex API.

Extracted from scripts/etl_sheet_to_dois.py's original private
_resolve_pmid_via_openalex, which is now a thin call-through to this shared
version -- both scripts/etl_sheet_to_dois.py and scripts/qiita_stage2_load.py
need the identical PMID-to-DOI resolution logic.
"""

from typing import Optional

import requests

from src.utils import get_logger

logger = get_logger(__name__)

OPENALEX_BASE = "https://api.openalex.org"
USER_AGENT = "KnightGPT/1.0 (mailto:knightgpt@ucsd.edu)"


def resolve_pmid_to_doi(pmid: str, session: requests.Session) -> Optional[str]:
    """Resolve a PubMed ID to a DOI via OpenAlex. Returns None (never
    raises) if the lookup fails or no DOI is found -- callers should treat
    this as a normal, non-fatal per-item outcome, not an error to catch."""
    try:
        resp = session.get(
            f"{OPENALEX_BASE}/works",
            params={"filter": f"ids.pmid:{pmid}"},
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if results and results[0].get("doi"):
            return results[0]["doi"].replace("https://doi.org/", "")
    except Exception as e:
        logger.debug(f"OpenAlex PMID lookup failed for {pmid}: {e}")
    return None
