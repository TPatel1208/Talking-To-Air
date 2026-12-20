-- What grafana_reader may read: how runs and steps ended and what each model
-- call cost, never who ran them or what they asked for. Column grants, so a
-- query naming user_id, conversation_id, params or result is refused by
-- Postgres. No other table is granted. Backend/tests/test_observability_postgres.py
-- runs this file and every dashboard query against the real tables.
REVOKE ALL ON harness_runs, harness_trace_entries, llm_usage FROM grafana_reader;

GRANT SELECT (id, mode, status, harness_release, parent_run_id, started, ended)
    ON harness_runs TO grafana_reader;

GRANT SELECT (run_id, seq, parent_seq, step, kind, capability, status, failure_category, reason, started, seconds)
    ON harness_trace_entries TO grafana_reader;

GRANT SELECT (at, feature, step, model, outcome, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens)
    ON llm_usage TO grafana_reader;
