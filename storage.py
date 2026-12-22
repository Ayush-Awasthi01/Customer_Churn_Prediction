"""Small transaction boundary shared by the Postgres app and local SQLite tests."""
import sqlite3
import ssl
from contextlib import closing, contextmanager

from flask import current_app
from scoring import ROOT


def connect():
    config = current_app.config
    if config["DATABASE_URL"]:
        import psycopg2
        return psycopg2.connect(config["DATABASE_URL"], connect_timeout=8, sslmode="verify-full",
                                sslrootcert=ssl.get_default_verify_paths().cafile or "system")
    if config["HOSTED"]:
        raise RuntimeError("Persistent storage not configured")
    path = config["DB_PATH"]
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript((ROOT / "accounts.sql").read_text(encoding="utf-8"))
    return db


class Queries:
    def __init__(self, cursor, postgres):
        self.cursor = cursor
        self.postgres = postgres

    def run(self, sql, args=()):
        self.cursor.execute(sql.replace("?", "%s") if self.postgres else sql, args)
        return self.cursor

    def one(self, sql, args=(), lock=False):
        if lock and self.postgres:
            sql += " FOR UPDATE"
        return self.run(sql, args).fetchone()

    def scope(self, user_id):
        if self.postgres:
            # Transaction-local so pooled connections never retain a user's identity.
            self.one("SELECT set_config('churn.user_id', ?, true)", (user_id,))


@contextmanager
def transaction():
    with closing(connect()) as db, db, closing(db.cursor()) as cursor:
        dbq = Queries(cursor, bool(current_app.config["DATABASE_URL"]))
        if dbq.postgres:
            dbq.run("SET LOCAL statement_timeout = '5s'")
            dbq.run("SET LOCAL lock_timeout = '2s'")
            dbq.run("SET LOCAL idle_in_transaction_session_timeout = '12s'")
        yield dbq
