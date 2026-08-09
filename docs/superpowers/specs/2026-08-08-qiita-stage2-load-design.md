# Qiita Stage 2 Metadata Load and Paper Cross-Referencing

## Context

Part 3 of knightGPT's NRP deployment plan is: Qiita structured ingestion → paper↔study cross-referencing → a unified MCP server. Stage 1 (a redbiom-based study registry — study ID, sample count, redbiom contexts) is done and merged: 838 rows live in a `qiita_studies` table on NRP Postgres, with `title`/`abstract`/`principal_investigator`/`funding`/`metadata`/`metadata_backfilled_at` deliberately left `NULL`, reserved for this stage.

Real, live Qiita database access — blocked all session on network/credential grounds from Barnacle2 — was unblocked by asking Dhruv (maintainer of a related lab tool, QiitaExplore, which already has working DB access to Qiita's real Postgres) to run two read-only SQL queries and hand back CSVs. This was a one-time data pull, not an ongoing access grant. The two CSVs now sit on Cosmos scratch at `/cosmos/vast/scratch/l1joseph/knightgpt/data/qiita_stage2/`:

- `qiita_study_metadata.csv` (1,580 rows): `study_id, study_title, study_abstract, study_description, study_alias, funding, ebi_study_accession, pi_name, pi_email, pi_affiliation` — every public study in Qiita's real database, not just the 838 redbiom happened to index.
- `qiita_study_publications.csv` (1,533 rows): `study_id, publication, is_doi` — Qiita's own native study↔DOI/PMID linkage (from the real `qiita.study_publication`/`qiita.publication` tables), not something knightGPT has to fuzzy-match itself. `publication` is a DOI when `is_doi` is true, a PMID otherwise.

This spec covers loading both CSVs into NRP Postgres and producing the actual paper↔study cross-reference — the deliverable part 3's second phase exists for.

## Decisions

- **Insert new rows for all 1,580 studies, not just update the existing 838.** `qiita_studies` becomes keyed by "every public study Qiita has metadata for," with `sample_count`/`contexts` staying `NULL` for the ~742 studies redbiom's index never covered — an honest reflection of what's actually known about each study, not a scope restriction inherited from Stage 1's incidental coverage.
- **Resolve PMIDs to DOIs now, via OpenAlex, not later.** `_resolve_pmid_via_openalex` already exists in `scripts/etl_sheet_to_dois.py` (PMID → OpenAlex `/works?filter=ids.pmid:<pmid>` → DOI), just not exposed as reusable code. Generalizing it now gets full cross-referencing coverage in this same pass rather than deferring a meaningful chunk of the publication links to an unscheduled follow-up.
- **A local script with `kubectl port-forward`, not a new Kubernetes Job.** Every prior NRP data-loading workload (paper ingestion, Qiita Stage 1) ran inside a Job because it needed to fetch data live from inside the cluster's network context, often at real scale. This job has neither property: the input data is already sitting on Cosmos scratch, the only remaining network call (OpenAlex, for ~a few hundred PMIDs at most) needs nothing but outbound internet, and 1,580 rows is not a scale problem. Building a Dockerfile, CI workflow, and Job manifest for a one-time, already-local, small load would be real, unjustified overhead. The port-forward pattern is already established precedent (`scripts/apply_schema.py --dsn`), just not yet used for bulk data, only schema DDL.
- **Schema evolution needs a real fix, not a workaround.** `apply_schema.py` executes `sql/schema.sql` verbatim; every statement in it is `CREATE TABLE IF NOT EXISTS`, which is a no-op against an already-existing table — it does not add new columns. `qiita_studies` needs new columns (`pi_name`/`pi_email`/`pi_affiliation` replacing the single `principal_investigator`; `study_description`/`study_alias`/`ebi_study_accession` newly added) that the existing tooling has no way to apply. Rather than hand-rolling a one-off migration outside the established schema-application path, `sql/schema.sql` gains idempotent `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` statements alongside its existing `CREATE TABLE IF NOT EXISTS` pattern, and `apply_schema.py` keeps working exactly as before (run the whole file, verify pgGraph registration) — this fixes the gap for every future schema change to an existing table, not just this one.
- **`principal_investigator` (single text column) is replaced, not kept alongside the new three-column PI representation.** The CSV's `pi_name`/`pi_email`/`pi_affiliation` split is more useful and specific than a single freeform text field would ever be; keeping both would mean two representations of the same fact with no clear source of truth. Since `principal_investigator` was never populated (Stage 1 never wrote to it), dropping it loses nothing.
- **A new `paper_study_links` table is the actual cross-reference deliverable**, not just an ad hoc query. `qiita_study_publications` stores Qiita's raw claim (a study cites/is described by paper X); `paper_study_links` stores the *confirmed* link — rows where `qiita_study_publications.doi` (whether originally a DOI or PMID-resolved) has a real match in `papers.doi`. Keeping this as a first-class table (not a view or a one-off report) means it can be queried directly by later work (the eventual MCP server) without re-deriving the join every time, and the table format matches this repo's existing convention of persisting derived-but-important facts (e.g. `chunk_edges` is a materialized derived relationship, not a view over `chunks`).

## Architecture

A single local Python script (`scripts/qiita_stage2_load.py`), run once from wherever the two CSVs are reachable (Cosmos, where they already sit), connecting to NRP Postgres via `kubectl port-forward` + a `--dsn` flag (mirroring `apply_schema.py`'s exact CLI convention). No new Docker image, no CI workflow, no Kubernetes manifest.

## Components

- **`sql/schema.sql`** (extended):
  ```sql
  ALTER TABLE qiita_studies DROP COLUMN IF EXISTS principal_investigator;
  ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS pi_name text;
  ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS pi_email text;
  ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS pi_affiliation text;
  ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS study_description text;
  ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS study_alias text;
  ALTER TABLE qiita_studies ADD COLUMN IF NOT EXISTS ebi_study_accession text;

  CREATE TABLE IF NOT EXISTS qiita_study_publications (
      study_id     bigint NOT NULL REFERENCES qiita_studies(study_id),
      publication  text NOT NULL,
      is_doi       boolean NOT NULL,
      doi          text,
      resolved_at  timestamptz,
      PRIMARY KEY (study_id, publication)
  );

  CREATE TABLE IF NOT EXISTS paper_study_links (
      paper_doi  text NOT NULL REFERENCES papers(doi),
      study_id   bigint NOT NULL REFERENCES qiita_studies(study_id),
      linked_at  timestamptz NOT NULL DEFAULT now(),
      PRIMARY KEY (paper_doi, study_id)
  );
  ```
  `qiita_study_publications.doi` is nullable: populated immediately for `is_doi = true` rows (copy of `publication`), populated after successful OpenAlex resolution for `is_doi = false` rows, left `NULL` if resolution fails or is never attempted for that row — the row itself (with the raw PMID preserved in `publication`) is never dropped, so a failed resolution is visible and revisitable, not silently lost.
- **`scripts/apply_schema.py`**: unchanged in behavior/CLI — still reads and executes the whole `sql/schema.sql` file, still verifies pgGraph registration afterward. The `ALTER TABLE` statements above are new content in the file it already runs verbatim; no code change needed here, since `ALTER ... ADD COLUMN IF NOT EXISTS` / `DROP COLUMN IF EXISTS` are already idempotent SQL, matching the file's existing idempotency convention.
- **`scripts/qiita_stage2_load.py`** (new): pure functions plus an orchestrator.
  - `parse_metadata_csv(path: Path) -> list[dict]` — reads the metadata CSV, returns one normalized dict per row (matching the new `qiita_studies` columns).
  - `parse_publications_csv(path: Path) -> list[dict]` — reads the publications CSV, returns one dict per row (`study_id`, `publication`, `is_doi`).
  - `resolve_pmid_to_doi(pmid: str, session: requests.Session) -> str | None` — generalized from `etl_sheet_to_dois.py`'s `_resolve_pmid_via_openalex`, moved somewhere both scripts can import it from (either promoted into `src/ingestion/doi_resolver.py`, or a new small shared module — decide during planning based on which produces the cleaner import graph) rather than staying duplicated.
  - An orchestrator function tying these together: apply schema (shell out to `apply_schema.py` or reuse its `apply_schema()` function directly), load metadata (upsert), load publications (resolving PMIDs as it goes), then run the `paper_study_links` population query.

## Data Flow

Port-forward to `knightgpt-postgres` → apply schema changes → parse metadata CSV → upsert all 1,580 rows into `qiita_studies` (insert new studies, update existing rows' metadata columns only — `sample_count`/`contexts`/`ingested_at` from Stage 1 stay untouched — set `metadata_backfilled_at = now()`) → parse publications CSV → for each row, if `is_doi` copy `publication` into `doi` directly, else call `resolve_pmid_to_doi` → upsert into `qiita_study_publications` → run `INSERT INTO paper_study_links (paper_doi, study_id) SELECT qsp.doi, qsp.study_id FROM qiita_study_publications qsp JOIN papers p ON p.doi = qsp.doi ON CONFLICT DO NOTHING` → log a summary (studies loaded, publications loaded, PMIDs resolved/failed, paper-study links found).

## Error Handling

A malformed CSV row (missing required field, unparseable `study_id`) is caught, logged, and skipped — the load continues with the remaining rows, matching Stage 1's established per-item-tolerant philosophy. A failed OpenAlex PMID resolution is caught, logged, and leaves that row's `doi` `NULL` rather than failing the whole run — non-fatal, matching the same philosophy, and revisitable later since the raw PMID stays in `publication`. Schema application failure (the one thing everything else depends on) is fatal — matches `apply_schema.py`'s existing behavior of raising loudly rather than silently continuing with a broken schema.

## Testing

Unit tests (TDD, `@pytest.mark.unit`, local imports, one assertion per test — matching `tests/test_qiita_registry_ingest.py`'s established style) for `parse_metadata_csv` and `parse_publications_csv` against small fixture CSV content, covering: normal rows, a row with an empty/missing optional field, and a malformed row (bad `study_id`) being skipped rather than raising. `resolve_pmid_to_doi` and the database orchestration are live-verified during the actual run rather than unit-tested, matching this repo's established convention of only unit-testing pure, network/DB-free logic. Live verification: row counts across all three tables (`qiita_studies` now at 1,580, `qiita_study_publications` at ~1,533, `paper_study_links` at however many real matches exist), a spot-check that study 10317 (the project's established sanity-check target) now has a real title and abstract, and confirmation that at least some real `paper_study_links` rows exist and look correct (a paper DOI that's genuinely both in `papers` and linked to a real Qiita study).
