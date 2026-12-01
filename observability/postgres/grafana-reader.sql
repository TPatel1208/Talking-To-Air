-- Creates or updates grafana_reader, the role Grafana's harness trace data
-- source signs in as. The grafana-db-reader service runs this with psql on
-- every start, so running it again is safe. The password is
-- GRAFANA_DB_PASSWORD from .env, passed as the psql variable reader_password.
\set ON_ERROR_STOP on

SELECT 'CREATE ROLE grafana_reader'
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'grafana_reader') \gexec

ALTER ROLE grafana_reader WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOINHERIT
    PASSWORD :'reader_password';
ALTER ROLE grafana_reader SET default_transaction_read_only = on;
ALTER ROLE grafana_reader SET statement_timeout = '30s';

GRANT CONNECT ON DATABASE talking_to_air_memory TO grafana_reader;
GRANT USAGE ON SCHEMA public TO grafana_reader;

\i /sql/grafana-grants.sql
