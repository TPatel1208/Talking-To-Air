-- Creates or updates grafana_reader, the role Grafana's harness trace data
-- source signs in as. The grafana-db-reader service runs this with psql on
-- every start, so running it again is safe. The password is
-- GRAFANA_DB_PASSWORD from .env, passed as the psql variable reader_password.
\set ON_ERROR_STOP on

-- The ALTER ROLE below carries the password. Postgres logs a failing
-- statement's text by default, and Alloy ships the database's log to Loki, so
-- this session never writes a statement to the server log.
SET log_statement = 'none';
SET log_min_error_statement = panic;
SET log_min_duration_statement = -1;

SELECT 'CREATE ROLE grafana_reader'
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'grafana_reader') \gexec

ALTER ROLE grafana_reader WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOINHERIT
    PASSWORD :'reader_password';
ALTER ROLE grafana_reader SET default_transaction_read_only = on;
ALTER ROLE grafana_reader SET statement_timeout = '30s';

GRANT CONNECT ON DATABASE talking_to_air_memory TO grafana_reader;
GRANT USAGE ON SCHEMA public TO grafana_reader;

-- The backend creates the trace and usage tables; before it has, there is
-- nothing to grant, and the next start applies the grants.
SELECT to_regclass('public.harness_runs') IS NOT NULL
   AND to_regclass('public.harness_trace_entries') IS NOT NULL
   AND to_regclass('public.llm_usage') IS NOT NULL AS have_tables \gset
\if :have_tables
\i /sql/grafana-grants.sql
\else
\echo 'The harness trace and llm_usage tables do not exist yet; grafana_reader gets its grants on the next start.'
\endif
