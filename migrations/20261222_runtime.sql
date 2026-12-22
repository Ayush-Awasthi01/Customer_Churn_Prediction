-- Apply as owner in one transaction after accounts.sql and policies.sql.
-- Safe to repeat. No existing data is copied, changed or removed.
BEGIN;
SET LOCAL lock_timeout = '3s';
SET LOCAL statement_timeout = '8s';
CREATE TABLE IF NOT EXISTS public.cw_request_windows (
    scope_hash TEXT PRIMARY KEY,
    expires BIGINT NOT NULL,
    hits INTEGER NOT NULL CHECK (hits > 0)
);
CREATE INDEX IF NOT EXISTS cw_request_expiry ON public.cw_request_windows (expires);
REVOKE ALL ON public.cw_request_windows FROM PUBLIC, churn_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.cw_request_windows TO churn_app;
DO $migration$
BEGIN
    IF to_regclass('public.reports') IS NOT NULL THEN
        REVOKE ALL PRIVILEGES ON public.reports FROM churn_app;
        IF has_table_privilege('churn_app','public.reports','SELECT,INSERT,UPDATE,DELETE,TRUNCATE') THEN
            RAISE EXCEPTION 'Legacy grants are still inherited';
        END IF;
    END IF;
END;
$migration$;
COMMIT;
