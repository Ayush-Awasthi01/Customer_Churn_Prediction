"""Atomic fixed-window budgets for private traffic, shared by all app workers."""
import hashlib
import time

from flask import g, jsonify

from storage import transaction


def consume(db, key, maximum, period, at=None):
    """Reserve one slot. Competing updates serialize on the same indexed row."""
    ts = int(time.time()) if at is None else at
    # No raw IP addresses or account identifiers in the counter table.
    scope_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
    row = db.one("""INSERT INTO cw_request_windows (scope_hash, expires, hits)
                    VALUES (?, ?, 1)
                    ON CONFLICT(scope_hash) DO UPDATE SET
                      expires=CASE WHEN cw_request_windows.expires<=? THEN excluded.expires
                                   ELSE cw_request_windows.expires END,
                      hits=CASE WHEN cw_request_windows.expires<=? THEN 1
                                ELSE cw_request_windows.hits+1 END
                    WHERE cw_request_windows.expires<=? OR cw_request_windows.hits<?
                    RETURNING hits""", (scope_hash, ts+period, ts, ts, ts, maximum))
    if row and row[0] == 1:
        db.run("""DELETE FROM cw_request_windows WHERE scope_hash IN
                  (SELECT scope_hash FROM cw_request_windows WHERE expires<=?
                   ORDER BY expires,scope_hash LIMIT 64) AND expires<=?""", (ts, ts))
    return row is not None


def rejected(seconds):
    g.event = "rate_limited"
    response = jsonify(error="Request limit reached. Wait and try again.")
    response.headers["Retry-After"] = str(seconds)
    return response, 429


def shared_limit():
    # Commit before credential checking. Rejected input and rollbacks count too.
    category, ip, maximum, period = g.request_budget
    with transaction() as db:
        allowed = consume(db, "source:"+category+":"+ip, maximum, period)
    return None if allowed else rejected(period)
