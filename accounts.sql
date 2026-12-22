CREATE TABLE IF NOT EXISTS cw_users (
    id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    recovery_hash TEXT NOT NULL,
    created_at BIGINT NOT NULL,
    failures INTEGER NOT NULL DEFAULT 0,
    first_failure BIGINT NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS cw_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES cw_users(id) ON DELETE CASCADE,
    csrf TEXT NOT NULL,
    started BIGINT NOT NULL,
    last_used BIGINT NOT NULL,
    expires BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS cw_sessions_user ON cw_sessions(user_id, started DESC);
CREATE INDEX IF NOT EXISTS cw_sessions_expiry ON cw_sessions(expires);
CREATE TABLE IF NOT EXISTS cw_reports (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES cw_users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    version TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('single', 'batch')),
    customers INTEGER NOT NULL CHECK (customers BETWEEN 1 AND 2000),
    flagged INTEGER NOT NULL CHECK (flagged BETWEEN 0 AND customers),
    mean_risk DOUBLE PRECISION NOT NULL CHECK (mean_risk BETWEEN 0 AND 1),
    threshold INTEGER NOT NULL CHECK (threshold BETWEEN 1 AND 99)
);
CREATE INDEX IF NOT EXISTS cw_reports_user_date ON cw_reports(user_id, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS cw_audit (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES cw_users(id) ON DELETE CASCADE,
    action TEXT NOT NULL,
    occurred BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS cw_audit_user ON cw_audit(user_id, occurred DESC);

CREATE TABLE IF NOT EXISTS cw_request_windows (
    scope_hash TEXT PRIMARY KEY,
    expires BIGINT NOT NULL,
    hits INTEGER NOT NULL CHECK (hits > 0)
);
CREATE INDEX IF NOT EXISTS cw_request_expiry ON cw_request_windows (expires);
