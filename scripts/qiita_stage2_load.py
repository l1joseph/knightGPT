#!/usr/bin/env python3
"""Qiita Stage 2 metadata load and paper<->study cross-referencing.

Loads two already-fetched CSVs (real Qiita study metadata, and Qiita's own
native study<->publication DOI/PMID linkage) into NRP Postgres, resolving
PMIDs to DOIs via OpenAlex, and populates paper_study_links -- the confirmed
paper<->study cross-reference -- by joining against the existing papers
table. One-time local script, no live external API call from inside the
cluster is needed except OpenAlex, so this runs via kubectl port-forward
rather than a Kubernetes Job.
"""

import csv
from pathlib import Path


def parse_metadata_csv(path: Path) -> list[dict]:
    """Parse the Qiita study metadata CSV into normalized dicts.

    study_id is cast to int (rows with a non-numeric study_id are skipped
    and logged, not raised). Empty-string optional fields are normalized to
    None so they upsert as SQL NULL, not an empty string.
    """
    from src.utils import get_logger

    logger = get_logger(__name__)
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                study_id = int(row["study_id"])
            except (ValueError, KeyError):
                logger.warning(f"Skipping metadata row with unparseable study_id: {row.get('study_id')!r}")
                continue
            rows.append({
                "study_id": study_id,
                "study_title": row["study_title"] or None,
                "study_abstract": row["study_abstract"] or None,
                "study_description": row["study_description"] or None,
                "study_alias": row["study_alias"] or None,
                "funding": row["funding"] or None,
                "ebi_study_accession": row["ebi_study_accession"] or None,
                "pi_name": row["pi_name"] or None,
                "pi_email": row["pi_email"] or None,
                "pi_affiliation": row["pi_affiliation"] or None,
            })
    return rows


def parse_publications_csv(path: Path) -> list[dict]:
    """Parse the Qiita study<->publication CSV into normalized dicts.

    study_id is cast to int (rows with a non-numeric study_id are skipped
    and logged, not raised). is_doi is the literal string "t"/"f" (Postgres's
    own \\copy boolean export format) -- cast to a real bool, not "True"/"False"
    or "1"/"0".
    """
    from src.utils import get_logger

    logger = get_logger(__name__)
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                study_id = int(row["study_id"])
            except (ValueError, KeyError):
                logger.warning(f"Skipping publication row with unparseable study_id: {row.get('study_id')!r}")
                continue
            rows.append({
                "study_id": study_id,
                "publication": row["publication"],
                "is_doi": row["is_doi"] == "t",
            })
    return rows
