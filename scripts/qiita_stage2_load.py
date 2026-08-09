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

import argparse
import asyncio
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import asyncpg
import requests

from src.ingestion.openalex_pmid_resolver import resolve_pmid_to_doi
from src.utils import get_logger, get_pg_pool, setup_logging

logger = get_logger(__name__)

DEFAULT_METADATA_CSV = Path("/cosmos/vast/scratch/l1joseph/knightgpt/data/qiita_stage2/qiita_study_metadata.csv")
DEFAULT_PUBLICATIONS_CSV = Path("/cosmos/vast/scratch/l1joseph/knightgpt/data/qiita_stage2/qiita_study_publications.csv")

# Matches a leading https://doi.org/, http://doi.org/, dx.doi.org/, bare
# (schemeless) doi.org/, or bare doi:/doi/ prefix (any case) -- the forms
# real Qiita publication strings show up in even when is_doi=True claims
# they're "already a bare DOI" (verified against the live table: 20/883
# real doi values didn't start with "10." before this normalization
# existed, including a schemeless "doi.org/10.xxx" form not explicitly
# called out in this fix's original spec but present in the real data).
_DOI_PREFIX_RE = re.compile(
    r"^(?:(?:https?://)?(?:dx\.)?doi\.org/|doi[:/])",
    re.IGNORECASE,
)


def _normalize_doi(raw: str) -> str:
    """Normalize a raw DOI-ish string to the bare, lowercase form used by
    papers.doi (e.g. "10.1038/nature07540"). Strips a leading
    https://doi.org/, http://doi.org/, dx.doi.org/, doi.org/ (schemeless),
    or doi:/doi/ prefix (case-insensitive), trims whitespace, and
    lowercases the result. Does not otherwise validate or reshape the DOI
    -- e.g. a handful of live rows are missing the "10." registrant prefix
    entirely (raw Qiita data-entry errors, not a URL/prefix form), and
    those pass through unchanged since there's nothing well-defined to
    strip."""
    stripped = raw.strip()
    stripped = _DOI_PREFIX_RE.sub("", stripped)
    return stripped.strip().lower()


_DOI_SHAPE_RE = re.compile(r"^10\.\d{4,9}/\S+$")


def _looks_like_doi(candidate: str) -> bool:
    """True if candidate has the basic shape of a real DOI
    (10.<4-9 digit registrant>/<suffix>, no embedded whitespace).

    Qiita's own publications export has is_doi=True rows whose publication
    is not actually DOI-shaped at all -- confirmed live, e.g. study 928's
    publication is the bare digit string "21085198" (a PMID) with
    is_doi=True. Some of these are also the is_doi=True half of a
    duplicate (study_id, publication) key whose is_doi=False twin holds
    the real PMID-to-resolve for the literal same key (see
    _load_publications's module-level docstring note on this). Without
    this guard, _load_publications would COALESCE that bogus value
    straight into doi -- for a duplicate-key row, clobbering a real,
    previously-resolved DOI with garbage the moment OpenAlex resolution
    for the companion row fails or is skipped (this happened live: an
    OpenAlex daily-budget exhaustion on 2026-08-08 did exactly this to
    studies 928/10251/10324 before this guard existed. Recovery was
    deliberately deferred rather than hand-patched live -- the next real
    run of this script, once OpenAlex's budget resets, self-heals them via
    its normal idempotent COALESCE logic now that this guard is in place.
    See .superpowers/sdd/2026-08-08-qiita-stage2-load/progress.md for the
    full incident writeup)."""
    return bool(_DOI_SHAPE_RE.match(candidate))


def parse_metadata_csv(path: Path) -> list[dict]:
    """Parse the Qiita study metadata CSV into normalized dicts.

    study_id is cast to int (rows with a non-numeric study_id are skipped
    and logged, not raised). Empty-string optional fields are normalized to
    None so they upsert as SQL NULL, not an empty string.
    """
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


async def _load_metadata(pool, rows: list[dict]) -> int:
    """Upsert study metadata into qiita_studies. Inserts a new row (with
    sample_count=0, matching the column's NOT NULL constraint, since Stage 1
    never covered this study) if study_id doesn't already exist; otherwise
    only updates the Stage 2 metadata columns, leaving sample_count/contexts/
    ingested_at (Stage 1's own data) untouched."""
    async with pool.acquire() as conn:
        for row in rows:
            await conn.execute(
                """
                INSERT INTO qiita_studies (
                    study_id, sample_count, title, abstract, funding,
                    pi_name, pi_email, pi_affiliation, study_description,
                    study_alias, ebi_study_accession, metadata_backfilled_at
                )
                VALUES ($1, 0, $2, $3, $4, $5, $6, $7, $8, $9, $10, now())
                ON CONFLICT (study_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    abstract = EXCLUDED.abstract,
                    funding = EXCLUDED.funding,
                    pi_name = EXCLUDED.pi_name,
                    pi_email = EXCLUDED.pi_email,
                    pi_affiliation = EXCLUDED.pi_affiliation,
                    study_description = EXCLUDED.study_description,
                    study_alias = EXCLUDED.study_alias,
                    ebi_study_accession = EXCLUDED.ebi_study_accession,
                    metadata_backfilled_at = now()
                """,
                row["study_id"], row["study_title"], row["study_abstract"],
                row["funding"], row["pi_name"], row["pi_email"],
                row["pi_affiliation"], row["study_description"],
                row["study_alias"], row["ebi_study_accession"],
            )
    return len(rows)


async def _load_publications(pool, rows: list[dict]) -> dict:
    """Upsert study<->publication links into qiita_study_publications,
    resolving each PMID (is_doi=False) row to a DOI via OpenAlex first.
    A failed resolution leaves doi NULL for that row -- non-fatal, logged,
    the run continues. Two separate, fully-parameterized queries (rather
    than one query with conditionally-injected SQL fragments), since the
    is_doi=True branch never has a resolved_at to set (no PMID resolution
    happened) while the is_doi=False branch always does.

    The source publications CSV has a small number of duplicate
    (study_id, publication) keys where Qiita's own export disagrees with
    itself about is_doi for the literal same publication string -- a data
    quality quirk in Qiita's own tables, not something this script
    controls. Both ON CONFLICT clauses below therefore always overwrite
    is_doi and resolved_at with EXCLUDED's value (so whichever row is
    processed *last* for a given key wins outright, rather than an
    inconsistent mix of "first row's is_doi" plus "last row's doi"), and
    only COALESCE doi with the existing value -- never overwrite a
    previously-resolved/copied doi with a fresh NULL (e.g. a real DOI row
    followed by a *failed* PMID resolution on the same key must not erase
    the good DOI). The is_doi=True branch additionally only ever COALESCEs
    in a value that passes _looks_like_doi -- some of these duplicate-key
    pairs have an is_doi=True "publication" that is not actually DOI-shaped
    (a bare PMID digit string, confirmed live for studies 928/10251/10324),
    and without this guard that bogus value would otherwise legitimately
    win the COALESCE and clobber a real, previously-resolved doi the
    moment the paired is_doi=False row's resolution fails or is skipped.

    The metadata CSV was exported scoped to public studies only, while this
    publications CSV was not -- so some rows reference a study_id that was
    never loaded into qiita_studies by _load_metadata. qiita_study_publications
    has a NOT NULL FK on study_id, so those rows would otherwise raise
    asyncpg.exceptions.ForeignKeyViolationError and abort the whole run. Each
    row's INSERT is its own separate, auto-committed statement (no
    transaction wraps the loop), so catching per-row and continuing is safe
    -- no connection-state cleanup needed."""
    session = requests.Session()
    resolved = 0
    failed = 0
    orphaned_study_id = 0
    async with pool.acquire() as conn:
        for row in rows:
            if row["is_doi"]:
                normalized = _normalize_doi(row["publication"])
                doi_value = normalized if _looks_like_doi(normalized) else None
                try:
                    await conn.execute(
                        """
                        INSERT INTO qiita_study_publications (study_id, publication, is_doi, doi)
                        VALUES ($1, $2, $3, $4)
                        ON CONFLICT (study_id, publication) DO UPDATE SET
                            is_doi = EXCLUDED.is_doi,
                            doi = COALESCE(EXCLUDED.doi, qiita_study_publications.doi),
                            resolved_at = EXCLUDED.resolved_at
                        """,
                        row["study_id"], row["publication"], row["is_doi"],
                        doi_value,
                    )
                except asyncpg.exceptions.ForeignKeyViolationError:
                    orphaned_study_id += 1
                    logger.warning(
                        f"Skipping publication for study_id {row['study_id']} -- not present in "
                        "qiita_studies (likely a non-public study not covered by the metadata export)"
                    )
            else:
                doi = resolve_pmid_to_doi(row["publication"], session)
                if doi:
                    resolved += 1
                else:
                    failed += 1
                    logger.warning(f"Could not resolve PMID {row['publication']!r} (study {row['study_id']}) to a DOI")
                try:
                    await conn.execute(
                        """
                        INSERT INTO qiita_study_publications (study_id, publication, is_doi, doi, resolved_at)
                        VALUES ($1, $2, $3, $4, now())
                        ON CONFLICT (study_id, publication) DO UPDATE SET
                            is_doi = EXCLUDED.is_doi,
                            doi = COALESCE(EXCLUDED.doi, qiita_study_publications.doi),
                            resolved_at = EXCLUDED.resolved_at
                        """,
                        row["study_id"], row["publication"], row["is_doi"], doi,
                    )
                except asyncpg.exceptions.ForeignKeyViolationError:
                    orphaned_study_id += 1
                    logger.warning(
                        f"Skipping publication for study_id {row['study_id']} -- not present in "
                        "qiita_studies (likely a non-public study not covered by the metadata export)"
                    )
    return {
        "total": len(rows),
        "pmids_resolved": resolved,
        "pmids_failed": failed,
        "orphaned_study_id": orphaned_study_id,
    }


async def _populate_paper_study_links(pool) -> int:
    """Populate paper_study_links by joining qiita_study_publications.doi
    against papers.doi -- the actual confirmed cross-reference. The join is
    case-insensitive (lower() on both sides): qiita_study_publications.doi
    is normalized to lowercase for is_doi=True rows by _normalize_doi, but
    older rows loaded before that normalization existed (and papers.doi
    itself, whose own casing convention this script does not control) are
    not guaranteed lowercase, so an exact-`=` join would silently miss
    real matches that differ only in case."""
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            INSERT INTO paper_study_links (paper_doi, study_id)
            SELECT DISTINCT p.doi, qsp.study_id
            FROM qiita_study_publications qsp
            JOIN papers p ON lower(p.doi) = lower(qsp.doi)
            ON CONFLICT DO NOTHING
            """
        )
    # asyncpg's Execute returns a string like "INSERT 0 42"; take the last token.
    return int(result.split()[-1])


async def _run_stage2_load_async(metadata_csv: Path, publications_csv: Path) -> dict:
    pool = await get_pg_pool()
    try:
        metadata_rows = parse_metadata_csv(metadata_csv)
        logger.info(f"Parsed {len(metadata_rows)} metadata rows")
        studies_loaded = await _load_metadata(pool, metadata_rows)
        logger.info(f"Loaded {studies_loaded} studies")

        publication_rows = parse_publications_csv(publications_csv)
        logger.info(f"Parsed {len(publication_rows)} publication rows")
        pub_summary = await _load_publications(pool, publication_rows)
        logger.info(f"Loaded publications: {pub_summary}")

        links_created = await _populate_paper_study_links(pool)
        logger.info(f"Created {links_created} paper_study_links rows")

        return {
            "studies_loaded": studies_loaded,
            **pub_summary,
            "paper_study_links_created": links_created,
        }
    finally:
        await pool.close()


def run_stage2_load(metadata_csv: Path, publications_csv: Path) -> dict:
    """Run the full Stage 2 load: metadata upsert, publication upsert with
    PMID resolution, then paper_study_links population. Wraps the whole
    async orchestration in one asyncio.run() call so the Postgres pool
    never crosses an event-loop boundary."""
    return asyncio.run(_run_stage2_load_async(metadata_csv, publications_csv))


def main():
    parser = argparse.ArgumentParser(description="Load Qiita Stage 2 metadata and cross-reference papers")
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA_CSV)
    parser.add_argument("--publications-csv", type=Path, default=DEFAULT_PUBLICATIONS_CSV)
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()
    setup_logging(level=args.log_level)

    summary = run_stage2_load(args.metadata_csv, args.publications_csv)

    print("\nQiita Stage 2 Load Summary:")
    print(f"  Studies loaded: {summary['studies_loaded']}")
    print(f"  Publications: {summary['total']} ({summary['pmids_resolved']} PMIDs resolved, {summary['pmids_failed']} failed, {summary['orphaned_study_id']} orphaned study_id skipped)")
    print(f"  paper_study_links created: {summary['paper_study_links_created']}")


if __name__ == "__main__":
    main()
