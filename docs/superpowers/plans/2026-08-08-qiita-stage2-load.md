# Qiita Stage 2 Metadata Load and Paper Cross-Referencing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load two already-fetched CSVs of real Qiita study metadata and study↔publication (DOI/PMID) links into NRP Postgres, and produce a real, queryable paper↔study cross-reference.

**Architecture:** A one-time local Python script, run from wherever the CSVs are reachable, connecting to NRP Postgres via `kubectl port-forward` — no Docker image, no CI workflow, no Kubernetes manifest, since there's no live external API call needed from inside the cluster and no scale/GPU/recurring-schedule requirement.

**Tech Stack:** Python, `asyncpg`, `requests` (OpenAlex), existing `src/utils` settings/logging, Postgres.

## Global Constraints

- Input files (already on disk, do not re-fetch): `/cosmos/vast/scratch/l1joseph/knightgpt/data/qiita_stage2/qiita_study_metadata.csv` (1,580 rows, columns `study_id,study_title,study_abstract,study_description,study_alias,funding,ebi_study_accession,pi_name,pi_email,pi_affiliation`) and `qiita_study_publications.csv` (1,533 rows, columns `study_id,publication,is_doi`).
- Confirmed real CSV formatting (verified by reading actual rows, not assumed): `is_doi` is the literal string `t` or `f` (Postgres's own boolean CSV export format — 832 `t` rows, 701 `f` rows), not `True`/`False` or `1`/`0`. Empty optional fields (e.g. `funding`, `ebi_study_accession`) are empty strings between commas, not any sentinel value — treat empty string as `NULL` when upserting, not as the literal empty string. `is_doi = t` rows are already bare DOIs (e.g. `10.1038/nature07540`), not URL-prefixed — no normalization needed for those. `study_abstract` and other free-text fields contain embedded commas and are correctly CSV-quoted; use Python's `csv` module, never manual string splitting.
- **Insert new rows for every study in the metadata CSV, not just the existing 838** — `qiita_studies` becomes keyed by every public study Qiita has metadata for. `sample_count`/`contexts` stay whatever they already are (`NULL`/default for newly-inserted studies redbiom never covered) — never touched by this plan's upserts.
- **Resolve every `is_doi = f` (PMID) row to a DOI via OpenAlex now**, not deferred. A failed resolution leaves that row's `doi` column `NULL` (non-fatal, revisitable later — the raw PMID stays in `publication`), it does not fail the run.
- **No Docker/K8s Job.** This is a local script, run via `kubectl port-forward -n knightlab-ml svc/knightgpt-postgres 5432:5432` plus a `--dsn` CLI flag, mirroring `scripts/apply_schema.py`'s existing convention exactly.
- **`principal_investigator` (the old single-text-column PI representation) is dropped, replaced by `pi_name`/`pi_email`/`pi_affiliation`.** Confirmed via repo-wide grep: no code reads or writes this column (Stage 1 never populated it) — safe to drop, only documentation/comments reference it.
- Postgres connection pattern: `get_pg_pool()` from `src.utils`, pool created once and passed explicitly into functions that need it (never created/closed per-call), the whole async orchestration wrapped in exactly one `asyncio.run()` call — repeated `asyncio.run()` calls break asyncpg pool reuse, since a pool is bound to the event loop it was created on and `asyncio.run()` creates a new loop every call. This was a real bug hit and fixed in the prior Qiita Stage 1 sub-project; do not reintroduce it here.
- Follow existing code conventions: type hints, Google-style docstrings, `get_logger(__name__)` from `src.utils`, `@pytest.mark.unit` on new tests, local imports inside test functions (matching `tests/test_qiita_registry_ingest.py`'s established style). Only pure, network/DB-free functions get unit tests — `resolve_pmid_to_doi`, the Postgres orchestration, and the live run are verified live, not unit-tested, matching this repo's established convention for this exact class of code.

---

### Task 1: Schema changes — extend `qiita_studies`, add `qiita_study_publications` and `paper_study_links`

**Files:**
- Modify: `sql/schema.sql`

**Interfaces:**
- Produces: `qiita_studies` gains columns `pi_name text`, `pi_email text`, `pi_affiliation text`, `study_description text`, `study_alias text`, `ebi_study_accession text` (loses `principal_investigator`); new table `qiita_study_publications(study_id bigint, publication text, is_doi boolean, doi text, resolved_at timestamptz, PK (study_id, publication))`; new table `paper_study_links(paper_doi text, study_id bigint, linked_at timestamptz, PK (paper_doi, study_id))`. Consumed by Task 3's upsert/query logic.

- [ ] **Step 1: Update the `qiita_studies` `CREATE TABLE` block and add migration/new-table statements**

Replace the existing `qiita_studies` block in `sql/schema.sql` (currently lines 25-59) with:

```sql
CREATE TABLE IF NOT EXISTS qiita_studies (
    study_id                bigint PRIMARY KEY,
    sample_count            integer NOT NULL,
    contexts                jsonb NOT NULL DEFAULT '[]'::jsonb,
    title                   text,
    abstract                text,
    funding                 text,
    metadata                jsonb NOT NULL DEFAULT '{}'::jsonb,
    ingested_at             timestamptz NOT NULL DEFAULT now(),
    metadata_backfilled_at  timestamptz,
    pi_name                 text,
    pi_email                text,
    pi_affiliation          text,
    study_description       text,
    study_alias              text,
    ebi_study_accession     text
);

-- Migration for an already-existing qiita_studies table (the CREATE TABLE IF
-- NOT EXISTS above is a no-op against it, since the table already exists on
-- NRP Postgres from Stage 1): drop the single free-form PI column in favor
-- of the three-column representation Stage 2's actual source data provides,
-- and add the remaining Stage 2 columns. Idempotent -- safe to re-run, and a
-- no-op against a fresh database that already has the final shape from the
-- CREATE TABLE above (ADD COLUMN IF NOT EXISTS / DROP COLUMN IF EXISTS are
-- both no-ops when the column is already in the desired state).
ALTER TABLE qiita_studies DROP COLUMN IF EXISTS principal_investigator;
ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS pi_name text;
ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS pi_email text;
ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS pi_affiliation text;
ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS study_description text;
ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS study_alias text;
ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS ebi_study_accession text;

COMMENT ON TABLE qiita_studies IS
    'Qiita study registry. study_id/sample_count/contexts seeded from '
    'redbiom''s public index by scripts/qiita_registry_ingest.py (Stage 1). '
    'title/abstract/funding/pi_name/pi_email/pi_affiliation/'
    'study_description/study_alias/ebi_study_accession backfilled from a '
    'real Qiita database export by scripts/qiita_stage2_load.py (Stage 2) -- '
    'not every row has Stage 1 data (studies Stage 2 added that redbiom '
    'never indexed have NULL sample_count/contexts) or Stage 2 data yet.';

COMMENT ON COLUMN qiita_studies.sample_count IS
    'Sum of per-context sample counts, NOT a distinct/deduplicated sample '
    'count. A study reprocessed under multiple redbiom contexts (different '
    'pipeline variants run over the same physical samples) has its samples '
    'counted once per context, inflating this total -- e.g. study 12949 has '
    'sample_count = 103662 across 6 contexts, versus 17277 for any single '
    'context (6x). See merge_context_results() in '
    'scripts/qiita_registry_ingest.py. NULL for studies Stage 2 added that '
    'redbiom never indexed.';

COMMENT ON COLUMN qiita_studies.study_id IS
    'For Stage-1-sourced rows: parsed from the leading numeric prefix of '
    'each redbiom sample ID (format <study_id>.<sample_name>), NOT queried '
    'from redbiom''s official qiita_study_id metadata field -- a deliberate '
    'Stage 1 simplification for performance, with a small chance of '
    'mismatch for "ambiguous" sample IDs. See the "KNOWN SIMPLIFICATION" '
    'block in scripts/qiita_registry_ingest.py. For Stage-2-only rows: the '
    'real study_id from Qiita''s own database.';

CREATE TABLE IF NOT EXISTS qiita_study_publications (
    study_id     bigint NOT NULL REFERENCES qiita_studies(study_id),
    publication  text NOT NULL,
    is_doi       boolean NOT NULL,
    doi          text,
    resolved_at  timestamptz,
    PRIMARY KEY (study_id, publication)
);

COMMENT ON TABLE qiita_study_publications IS
    'Qiita''s own native study<->publication linkage (from the real '
    'qiita.study_publication/qiita.publication tables), loaded by '
    'scripts/qiita_stage2_load.py. publication is the raw DOI or PMID '
    'string as Qiita stores it; is_doi distinguishes which. doi is the '
    'normalized, comparable-to-papers.doi value: a direct copy of '
    'publication when is_doi is true, or the result of resolving a PMID to '
    'a DOI via OpenAlex when is_doi is false -- NULL if that resolution '
    'failed or has not been attempted. resolved_at is set only when a PMID '
    'resolution was actually attempted (success or failure), so it stays '
    'NULL for rows that started out as DOIs.';

CREATE TABLE IF NOT EXISTS paper_study_links (
    paper_doi  text NOT NULL REFERENCES papers(doi),
    study_id   bigint NOT NULL REFERENCES qiita_studies(study_id),
    linked_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (paper_doi, study_id)
);

COMMENT ON TABLE paper_study_links IS
    'Confirmed paper<->study links: rows where qiita_study_publications.doi '
    'has a real match in papers.doi. Populated by '
    'scripts/qiita_stage2_load.py via a JOIN, not derived at query time, so '
    'later consumers (e.g. the eventual MCP server) do not need to '
    're-derive it.';
```

- [ ] **Step 2: Apply the schema to the live NRP Postgres**

```bash
kubectl port-forward -n knightlab-ml svc/knightgpt-postgres 5432:5432 &
PORT_FORWARD_PID=$!
sleep 2

PG_PASSWORD=$(kubectl get secret knightgpt-postgres-credentials -n knightlab-ml -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)
python scripts/apply_schema.py --dsn "postgresql://postgres:${PG_PASSWORD}@localhost:5432/knightgpt" --log-level INFO

kill $PORT_FORWARD_PID
```

Expected: `Schema applied` followed by `pgGraph registration verified: chunks table and similar_to edge present` (unrelated to this change, but always runs — seeing it succeed confirms the whole file executed without error, including the new `ALTER`/`CREATE` statements).

- [ ] **Step 3: Verify the schema changes live**

```bash
kubectl port-forward -n knightlab-ml svc/knightgpt-postgres 5432:5432 &
PORT_FORWARD_PID=$!
sleep 2
PG_PASSWORD=$(kubectl get secret knightgpt-postgres-credentials -n knightlab-ml -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)
psql "postgresql://postgres:${PG_PASSWORD}@localhost:5432/knightgpt" -c "\d qiita_studies"
psql "postgresql://postgres:${PG_PASSWORD}@localhost:5432/knightgpt" -c "\d qiita_study_publications"
psql "postgresql://postgres:${PG_PASSWORD}@localhost:5432/knightgpt" -c "\d paper_study_links"
kill $PORT_FORWARD_PID
```

Expected: `qiita_studies` shows `principal_investigator` gone and the 6 new columns present; `qiita_study_publications` and `paper_study_links` both exist with the columns/PK/FKs defined above; existing 838 rows in `qiita_studies` still intact (`sample_count`/`contexts` unaffected by an `ALTER ADD COLUMN`).

- [ ] **Step 4: Commit**

```bash
git add sql/schema.sql
git commit -m "feat(qiita): extend qiita_studies for Stage 2, add publication/paper-link tables"
```

---

### Task 2: PMID resolver extraction + CSV parsing pure functions (TDD)

**Files:**
- Create: `src/ingestion/openalex_pmid_resolver.py`
- Modify: `scripts/etl_sheet_to_dois.py` (use the extracted function instead of its own private copy)
- Create: `scripts/qiita_stage2_load.py` (this task adds only the two pure CSV-parsing functions; Task 3 adds the orchestrator)
- Test: `tests/test_qiita_stage2_load.py`

**Interfaces:**
- Produces: `resolve_pmid_to_doi(pmid: str, session: requests.Session) -> str | None` (in the new module); `parse_metadata_csv(path: Path) -> list[dict]`, `parse_publications_csv(path: Path) -> list[dict]` (in `scripts/qiita_stage2_load.py`) — all consumed by Task 3.

- [ ] **Step 1: Extract the PMID resolver into its own module**

`scripts/etl_sheet_to_dois.py` currently has a private `_resolve_pmid_via_openalex(pmid, session)` function (lines ~48-64) used only by its own `resolve_qiita_tracker`. This task's script needs the identical logic, so it's extracted into a shared module rather than duplicated.

Create `src/ingestion/openalex_pmid_resolver.py`:

```python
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
```

In `scripts/etl_sheet_to_dois.py`, replace the private `_resolve_pmid_via_openalex` function body with a call-through to the shared version (keep the name and call sites in that file unchanged, so nothing else in that script needs editing):

```python
def _resolve_pmid_via_openalex(pmid: str, session: requests.Session) -> str | None:
    """Resolve a PubMed ID to a DOI via OpenAlex."""
    from src.ingestion.openalex_pmid_resolver import resolve_pmid_to_doi
    return resolve_pmid_to_doi(pmid, session)
```

(Local import here matches this repo's existing convention for `scripts/` files importing from `src/` — see `src/ingestion/doi_resolver.py`'s own lazy-import comment for the same pattern in the other direction.)

- [ ] **Step 2: Write the failing tests for CSV parsing**

```python
# tests/test_qiita_stage2_load.py
"""Unit tests for the Qiita Stage 2 metadata load script."""

import csv
import tempfile
from pathlib import Path

import pytest


def _write_csv(rows: list[dict], fieldnames: list[str]) -> Path:
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="")
    writer = csv.DictWriter(tmp, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    tmp.close()
    return Path(tmp.name)


@pytest.mark.unit
def test_parse_metadata_csv_normal_row():
    from scripts.qiita_stage2_load import parse_metadata_csv

    path = _write_csv(
        [{
            "study_id": "77", "study_title": "A core gut microbiome",
            "study_abstract": "The human distal gut, harbours microbes.",
            "study_description": "desc", "study_alias": "turnbaugh_twins",
            "funding": "", "ebi_study_accession": "",
            "pi_name": "Jeff Gordon", "pi_email": "jgordon@wustl.edu",
            "pi_affiliation": "Washington University",
        }],
        fieldnames=["study_id", "study_title", "study_abstract", "study_description",
                    "study_alias", "funding", "ebi_study_accession", "pi_name",
                    "pi_email", "pi_affiliation"],
    )

    rows = parse_metadata_csv(path)

    assert rows == [{
        "study_id": 77, "study_title": "A core gut microbiome",
        "study_abstract": "The human distal gut, harbours microbes.",
        "study_description": "desc", "study_alias": "turnbaugh_twins",
        "funding": None, "ebi_study_accession": None,
        "pi_name": "Jeff Gordon", "pi_email": "jgordon@wustl.edu",
        "pi_affiliation": "Washington University",
    }]


@pytest.mark.unit
def test_parse_metadata_csv_skips_malformed_study_id():
    from scripts.qiita_stage2_load import parse_metadata_csv

    path = _write_csv(
        [
            {"study_id": "not_a_number", "study_title": "bad", "study_abstract": "",
             "study_description": "", "study_alias": "", "funding": "",
             "ebi_study_accession": "", "pi_name": "", "pi_email": "", "pi_affiliation": ""},
            {"study_id": "94", "study_title": "good", "study_abstract": "",
             "study_description": "", "study_alias": "", "funding": "",
             "ebi_study_accession": "", "pi_name": "", "pi_email": "", "pi_affiliation": ""},
        ],
        fieldnames=["study_id", "study_title", "study_abstract", "study_description",
                    "study_alias", "funding", "ebi_study_accession", "pi_name",
                    "pi_email", "pi_affiliation"],
    )

    rows = parse_metadata_csv(path)

    assert len(rows) == 1
    assert rows[0]["study_id"] == 94


@pytest.mark.unit
def test_parse_publications_csv_doi_and_pmid_rows():
    from scripts.qiita_stage2_load import parse_publications_csv

    path = _write_csv(
        [
            {"study_id": "77", "publication": "10.1038/nature07540", "is_doi": "t"},
            {"study_id": "77", "publication": "19043404", "is_doi": "f"},
        ],
        fieldnames=["study_id", "publication", "is_doi"],
    )

    rows = parse_publications_csv(path)

    assert rows == [
        {"study_id": 77, "publication": "10.1038/nature07540", "is_doi": True},
        {"study_id": 77, "publication": "19043404", "is_doi": False},
    ]


@pytest.mark.unit
def test_parse_publications_csv_skips_malformed_study_id():
    from scripts.qiita_stage2_load import parse_publications_csv

    path = _write_csv(
        [
            {"study_id": "oops", "publication": "10.1038/x", "is_doi": "t"},
            {"study_id": "94", "publication": "10.1038/y", "is_doi": "t"},
        ],
        fieldnames=["study_id", "publication", "is_doi"],
    )

    rows = parse_publications_csv(path)

    assert len(rows) == 1
    assert rows[0]["study_id"] == 94
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_qiita_stage2_load.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.qiita_stage2_load'`

- [ ] **Step 4: Create `scripts/qiita_stage2_load.py` with the two pure parsing functions**

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_qiita_stage2_load.py -v`
Expected: PASS (4 tests)

- [ ] **Step 6: Commit**

```bash
git add src/ingestion/openalex_pmid_resolver.py scripts/etl_sheet_to_dois.py scripts/qiita_stage2_load.py tests/test_qiita_stage2_load.py
git commit -m "feat(qiita): extract PMID resolver, add Stage 2 CSV parsing"
```

---

### Task 3: Orchestrator — load, resolve, link

**Files:**
- Modify: `scripts/qiita_stage2_load.py`

**Interfaces:**
- Consumes: `parse_metadata_csv`, `parse_publications_csv` (Task 2); `resolve_pmid_to_doi` (Task 2); `src.utils.get_logger`, `src.utils.get_pg_pool`, `src.utils.setup_logging`.
- Produces: `run_stage2_load(metadata_csv: Path, publications_csv: Path) -> dict` (the `main()` CLI entry point calls this) — the actual deliverable this plan exists to produce.

- [ ] **Step 1: Replace `scripts/qiita_stage2_load.py` with the full orchestrator**

Replace the whole file (the module docstring and the two functions from Task 2 carry over unchanged, moved below the new top-of-file imports):

```python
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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import requests

from src.ingestion.openalex_pmid_resolver import resolve_pmid_to_doi
from src.utils import get_logger, get_pg_pool, setup_logging

logger = get_logger(__name__)

DEFAULT_METADATA_CSV = Path("/cosmos/vast/scratch/l1joseph/knightgpt/data/qiita_stage2/qiita_study_metadata.csv")
DEFAULT_PUBLICATIONS_CSV = Path("/cosmos/vast/scratch/l1joseph/knightgpt/data/qiita_stage2/qiita_study_publications.csv")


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
    than one query with conditionally-injected SQL fragments) so resolved_at
    is only ever touched for rows where a PMID resolution was genuinely
    attempted -- it stays NULL/untouched for is_doi=True rows, which never
    needed resolving in the first place."""
    session = requests.Session()
    resolved = 0
    failed = 0
    async with pool.acquire() as conn:
        for row in rows:
            if row["is_doi"]:
                await conn.execute(
                    """
                    INSERT INTO qiita_study_publications (study_id, publication, is_doi, doi)
                    VALUES ($1, $2, $3, $4)
                    ON CONFLICT (study_id, publication) DO UPDATE SET
                        doi = EXCLUDED.doi
                    """,
                    row["study_id"], row["publication"], row["is_doi"], row["publication"],
                )
            else:
                doi = resolve_pmid_to_doi(row["publication"], session)
                if doi:
                    resolved += 1
                else:
                    failed += 1
                    logger.warning(f"Could not resolve PMID {row['publication']!r} (study {row['study_id']}) to a DOI")
                await conn.execute(
                    """
                    INSERT INTO qiita_study_publications (study_id, publication, is_doi, doi, resolved_at)
                    VALUES ($1, $2, $3, $4, now())
                    ON CONFLICT (study_id, publication) DO UPDATE SET
                        doi = EXCLUDED.doi,
                        resolved_at = now()
                    """,
                    row["study_id"], row["publication"], row["is_doi"], doi,
                )
    return {"total": len(rows), "pmids_resolved": resolved, "pmids_failed": failed}


async def _populate_paper_study_links(pool) -> int:
    """Populate paper_study_links by joining qiita_study_publications.doi
    against papers.doi -- the actual confirmed cross-reference."""
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            INSERT INTO paper_study_links (paper_doi, study_id)
            SELECT DISTINCT qsp.doi, qsp.study_id
            FROM qiita_study_publications qsp
            JOIN papers p ON p.doi = qsp.doi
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
    print(f"  Publications: {summary['total']} ({summary['pmids_resolved']} PMIDs resolved, {summary['pmids_failed']} failed)")
    print(f"  paper_study_links created: {summary['paper_study_links_created']}")


if __name__ == "__main__":
    main()
```

Note: `get_pg_pool()` reads the Postgres DSN from `settings.postgres.dsn` (the `POSTGRES_DSN` environment variable), not a CLI flag — set this env var before running (see Task 4), matching `scripts/qiita_registry_ingest.py`'s existing convention rather than `apply_schema.py`'s `--dsn`-flag convention (the two established patterns in this repo differ; this task follows the more common one used by every other Postgres-writing script apart from `apply_schema.py` itself).

- [ ] **Step 2: Run the existing tests to confirm nothing broke**

Run: `pytest tests/test_qiita_stage2_load.py -v`
Expected: PASS (still 4 tests — this task adds orchestration code, not new pure-logic tests; the orchestrator's live behavior is verified in Task 4)

- [ ] **Step 3: Commit**

```bash
git add scripts/qiita_stage2_load.py
git commit -m "feat(qiita): Stage 2 load orchestrator with PMID resolution and paper cross-referencing"
```

---

### Task 4: Live run and verification

**Files:**
- None (live infrastructure task)

**Interfaces:**
- Consumes: `scripts/qiita_stage2_load.py`'s `main()` (Task 3), the schema from Task 1, the two CSVs already on Cosmos scratch.
- Produces: the live, populated `qiita_studies` (backfilled), `qiita_study_publications`, and `paper_study_links` tables — the actual deliverable this plan exists for.

- [ ] **Step 1: Port-forward and run the script**

```bash
kubectl port-forward -n knightlab-ml svc/knightgpt-postgres 5432:5432 &
PORT_FORWARD_PID=$!
sleep 2

PG_PASSWORD=$(kubectl get secret knightgpt-postgres-credentials -n knightlab-ml -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)
export POSTGRES_DSN="postgresql://postgres:${PG_PASSWORD}@localhost:5432/knightgpt"

python scripts/qiita_stage2_load.py --log-level INFO

kill $PORT_FORWARD_PID
```

Expected: the script's own printed summary shows `Studies loaded: 1580`, publication counts close to `Publications: 1533 (~832 already-DOI + some subset of 701 PMIDs resolved, some failed)`, and a non-zero `paper_study_links created` count. Per Global Constraints, individual PMID resolution failures are expected and non-fatal — do not treat a `pmids_failed` count of, say, tens or low hundreds as a problem; OpenAlex won't have every PMID, especially older or non-standard ones.

- [ ] **Step 2: Verify real results**

```bash
kubectl port-forward -n knightlab-ml svc/knightgpt-postgres 5432:5432 &
PORT_FORWARD_PID=$!
sleep 2
PG_PASSWORD=$(kubectl get secret knightgpt-postgres-credentials -n knightlab-ml -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)
DSN="postgresql://postgres:${PG_PASSWORD}@localhost:5432/knightgpt"

psql "$DSN" -c "SELECT count(*) FROM qiita_studies;"
psql "$DSN" -c "SELECT count(*) FROM qiita_studies WHERE title IS NOT NULL;"
psql "$DSN" -c "SELECT study_id, title, pi_name FROM qiita_studies WHERE study_id = 10317;"
psql "$DSN" -c "SELECT count(*) FROM qiita_study_publications;"
psql "$DSN" -c "SELECT count(*) FROM qiita_study_publications WHERE doi IS NOT NULL;"
psql "$DSN" -c "SELECT count(*) FROM paper_study_links;"
psql "$DSN" -c "SELECT * FROM paper_study_links LIMIT 5;"

kill $PORT_FORWARD_PID
```

Expected: `qiita_studies` count is `1580` (all inserted/updated); most rows have `title IS NOT NULL` (all 1,580, since the metadata CSV was the source for every row); study 10317 (the project's established sanity-check target, the American Gut Project) now shows a real `title` and `pi_name`, not `NULL`; `qiita_study_publications` count is `1533`; a large majority have `doi IS NOT NULL` (832 originally-DOI rows plus however many of the 701 PMID rows resolved successfully); `paper_study_links` has at least a few real rows — for each, confirm the `paper_doi` genuinely exists in both `papers` and is genuinely linked to that `study_id` in `qiita_study_publications` (a basic sanity spot-check, not an exhaustive audit).

- [ ] **Step 3: Commit**

Nothing new to commit from this task (all code was committed in Tasks 1-3; this task is pure live verification) — confirm `git status` is clean before moving on.

```bash
git status --short
```

Expected: no uncommitted changes (aside from any pre-existing untracked files unrelated to this plan, e.g. `core`/`treehouse.toml`).

---

## Final Verification

```bash
kubectl port-forward -n knightlab-ml svc/knightgpt-postgres 5432:5432 &
PORT_FORWARD_PID=$!
sleep 2
PG_PASSWORD=$(kubectl get secret knightgpt-postgres-credentials -n knightlab-ml -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)
DSN="postgresql://postgres:${PG_PASSWORD}@localhost:5432/knightgpt"
psql "$DSN" -c "SELECT count(*) FROM qiita_studies; SELECT count(*) FROM qiita_study_publications; SELECT count(*) FROM paper_study_links;"
kill $PORT_FORWARD_PID
```

Expected: `qiita_studies` = 1580, `qiita_study_publications` = 1533, `paper_study_links` > 0. Real, queryable Qiita study metadata and a confirmed paper↔study cross-reference are now live on NRP Postgres, ready for the eventual MCP server to build on.
