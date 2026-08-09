-- sql/schema.sql
CREATE EXTENSION IF NOT EXISTS graph;

CREATE TABLE IF NOT EXISTS papers (
    doi        text PRIMARY KEY,
    title      text,
    metadata   jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS chunks (
    id           text PRIMARY KEY,
    paper_doi    text REFERENCES papers(doi),
    text         text NOT NULL,
    section      text,
    token_count  integer
);

CREATE TABLE IF NOT EXISTS chunk_edges (
    src_chunk_id text NOT NULL REFERENCES chunks(id),
    dst_chunk_id text NOT NULL REFERENCES chunks(id),
    similarity   real NOT NULL,
    PRIMARY KEY (src_chunk_id, dst_chunk_id)
);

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
    study_alias             text,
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
    'not every row has Stage 1 data (both sample_count and contexts are '
    'NOT NULL, so studies Stage 2 added that redbiom never indexed have '
    'sample_count = 0 and contexts = ''[]''::jsonb -- their column '
    'defaults -- never NULL; check contexts <> ''[]''::jsonb to find rows '
    'with real Stage 1 coverage) or Stage 2 data yet (check '
    'metadata_backfilled_at IS NULL for that).';

COMMENT ON COLUMN qiita_studies.sample_count IS
    'Sum of per-context sample counts, NOT a distinct/deduplicated sample '
    'count. A study reprocessed under multiple redbiom contexts (different '
    'pipeline variants run over the same physical samples) has its samples '
    'counted once per context, inflating this total -- e.g. study 12949 has '
    'sample_count = 103662 across 6 contexts, versus 17277 for any single '
    'context (6x). See merge_context_results() in '
    'scripts/qiita_registry_ingest.py. 0 -- the column''s NOT NULL default, '
    'never NULL -- for studies Stage 2 added that redbiom never indexed '
    '(contexts stays its ''[]''::jsonb default too for those rows).';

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
    'NULL for rows that started out as DOIs. Roughly 42% of the source '
    'publications export''s rows are dropped at load time (never inserted '
    'here at all, not even with a NULL doi) because they reference a '
    'study_id not present in qiita_studies: the metadata export that '
    'seeds qiita_studies was scoped to public studies only, while the '
    'publications export was not. See scripts/qiita_stage2_load.py''s '
    '_load_publications for the ForeignKeyViolationError handling that '
    'skips (and logs) these rows.';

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

-- pgGraph registration: chunks as nodes, chunk_edges as an edge-table relationship.
-- Idempotency is not assumed from pgGraph itself; each registration is wrapped
-- in its own DO block so re-running this file against an already-provisioned
-- database is always safe.
--
-- We do NOT know pgGraph's exact duplicate-registration SQLSTATE (no live
-- Postgres has been available to determine it during this migration), so we
-- deliberately do not narrow the WHEN OTHERS catch here. Instead we surface
-- every caught exception via RAISE NOTICE so a genuine failure (bad argument
-- name, type mismatch, etc.) is visible in the Postgres logs rather than
-- silently swallowed. scripts/apply_schema.py additionally verifies
-- registration succeeded by querying graph.registered_tables() /
-- graph.registered_edges() after applying this file and raises a Python
-- exception if either registration is missing, so a swallowed failure here
-- is caught loudly at the one point in the runbook where it's still cheap
-- to catch.
DO $$
BEGIN
  PERFORM graph.add_table(
      table_name := 'public.chunks'::regclass,
      id_column := 'id',
      columns := ARRAY['text', 'section']
  );
EXCEPTION WHEN OTHERS THEN
  RAISE NOTICE 'graph.add_table(public.chunks) raised % (%) -- ignored, assumed already registered; verify with SELECT * FROM graph.registered_tables()', SQLERRM, SQLSTATE;
END $$;

DO $$
BEGIN
  PERFORM graph.add_edge(
      from_table := 'public.chunk_edges'::regclass,
      from_column := 'src_chunk_id',
      to_table := 'public.chunks'::regclass,
      to_column := 'dst_chunk_id',
      label := 'similar_to',
      bidirectional := true,
      weight_column := 'similarity'
  );
EXCEPTION WHEN OTHERS THEN
  RAISE NOTICE 'graph.add_edge(public.chunk_edges) raised % (%) -- ignored, assumed already registered; verify with SELECT * FROM graph.registered_edges()', SQLERRM, SQLSTATE;
END $$;
