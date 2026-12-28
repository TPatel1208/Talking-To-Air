-- The document job tables, as Backend/tta_backend/document_jobs/store.py creates them when the app starts.
-- Safe to run again on a database that has them.

-- Jobs refer to documents, which the app otherwise creates (Backend/tta_backend/documents/store.py).

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    template TEXT,
    template_version INTEGER,
    facts JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS documents_by_user ON documents (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS document_jobs (
    id TEXT PRIMARY KEY,
    seq BIGSERIAL,
    document_id TEXT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    outline TEXT NOT NULL,
    outline_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('cancelled', 'done', 'paused', 'running')),
    reason TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS document_jobs_by_document ON document_jobs (document_id, seq);

CREATE UNIQUE INDEX IF NOT EXISTS document_jobs_one_unfinished ON document_jobs (document_id)
WHERE status IN ('paused', 'running');

CREATE INDEX IF NOT EXISTS document_jobs_running ON document_jobs (user_id, created_at, seq)
WHERE status = 'running';

CREATE TABLE IF NOT EXISTS document_job_steps (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES document_jobs (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    key TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('closing', 'confirm', 'evidence', 'section', 'staff')),
    status TEXT NOT NULL CHECK (status IN ('asking', 'cancelled', 'done', 'gap', 'pending', 'running', 'waiting')),
    inputs JSONB NOT NULL,
    depends_on TEXT[] NOT NULL DEFAULT '{}',
    section_id TEXT,
    base_version INTEGER,
    run_id TEXT,
    past_run_ids TEXT[] NOT NULL DEFAULT '{}',
    question JSONB,
    answers JSONB NOT NULL DEFAULT '{}',
    reason TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_check_at TIMESTAMPTZ,
    waiting_since TIMESTAMPTZ,
    claim_token TEXT,
    claimed_until TIMESTAMPTZ,
    claimed_at TIMESTAMPTZ,
    first_claimed_at TIMESTAMPTZ,
    retried_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    UNIQUE (job_id, key)
);

CREATE INDEX IF NOT EXISTS document_job_steps_unfinished ON document_job_steps (job_id)
WHERE status IN ('asking', 'pending', 'running', 'waiting');

CREATE INDEX IF NOT EXISTS document_job_steps_running ON document_job_steps (job_id) WHERE status = 'running';

CREATE INDEX IF NOT EXISTS document_job_steps_claimed
ON document_job_steps (job_id, claimed_at DESC, first_claimed_at DESC)
WHERE claimed_at IS NOT NULL;

CREATE INDEX IF NOT EXISTS document_jobs_by_user ON document_jobs (user_id);
