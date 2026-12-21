CREATE TABLE IF NOT EXISTS reports (
    id text PRIMARY KEY,
    owner_hash text NOT NULL,
    created_at text NOT NULL,
    version text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('single', 'batch')),
    customers integer NOT NULL CHECK (customers BETWEEN 1 AND 2000),
    flagged integer NOT NULL CHECK (flagged BETWEEN 0 AND customers),
    mean_risk real NOT NULL CHECK (mean_risk BETWEEN 0 AND 1),
    threshold integer NOT NULL CHECK (threshold BETWEEN 1 AND 99)
);
CREATE INDEX IF NOT EXISTS reports_owner_date ON reports(owner_hash, created_at DESC);
