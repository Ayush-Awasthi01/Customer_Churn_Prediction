"""Run against a new, temporary loopback PostgreSQL cluster. Never uses DATABASE_URL."""
import os
import secrets
import socket
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import app, EXAMPLE
from limits import consume
from storage import transaction
from test_app import register


def verify(port, password):
    base = dict(host="127.0.0.1", port=port, dbname="postgres", connect_timeout=4)
    app_password = secrets.token_hex(24)
    owner = psycopg2.connect(**base, user="test_owner", password=password)
    try:
        owner.autocommit = True
        with owner.cursor() as cur:
            cur.execute("CREATE ROLE churn_app LOGIN PASSWORD %s", (app_password,))
            for filename in ("schema.sql", "accounts.sql", "policies.sql"):
                cur.execute((ROOT / filename).read_text(encoding="utf-8"))
            cur.execute("GRANT ALL ON reports TO churn_app")
            cur.execute("INSERT INTO reports VALUES ('fixture','test','test','test','single',1,0,0.3,50)")
            migration = (ROOT / "migrations/20261222_runtime.sql").read_text(encoding="utf-8")
            cur.execute(migration)
            cur.execute(migration)
            cur.execute("SELECT id FROM reports")
            assert cur.fetchall() == [("fixture",)]
    finally:
        owner.close()

    def connect():
        return psycopg2.connect(**base, user="churn_app", password=app_password)

    def reserve(_):
        with app.app_context(), transaction() as db:
            return consume(db, "local-test", 3, 60)

    def browser():
        c = app.test_client()
        c.environ_base["HTTP_X_CHURNWISE"] = "1"
        return c

    with patch("storage.connect", connect), app.app_context():
        app.config.update(TESTING=True, HOSTED=True, DATABASE_URL="isolated", SITE_ORIGIN=None)
        a, b = browser(), browser()
        assert a.get("/readyz").status_code == 200
        register(a, "owner_one")
        cookie = a.get_cookie("__Host-churnwise")
        assert cookie and cookie.http_only and cookie.secure and cookie.same_site == "Strict"
        register(b, "owner_two")
        saved = a.post("/api/reports", json={"customer": EXAMPLE})
        assert saved.status_code == 200, saved.status_code
        report = saved.json["reports"][0]["id"]
        assert b.get("/api/reports").json["reports"] == []
        assert b.delete("/api/reports/" + report, json={}).status_code == 404
        assert a.get("/api/reports").json["reports"][0]["id"] == report
        with transaction() as db:
            assert db.one("SHOW statement_timeout")[0] == "5s"
            assert db.one("SHOW lock_timeout")[0] == "2s"
            assert db.one("SHOW idle_in_transaction_session_timeout")[0] == "12s"
            assert not db.one("SELECT has_table_privilege('reports','SELECT,INSERT,UPDATE,DELETE')")[0]
            assert db.one("SELECT count(*) FROM cw_reports")[0] == 0
            first = db.one("SELECT id FROM cw_users WHERE username=?", ("owner_one",))[0]
            other = db.one("SELECT id FROM cw_users WHERE username=?", ("owner_two",))[0]
            db.scope(first)
            assert db.run("SELECT id FROM cw_reports").fetchall() == [(report,)]
            assert db.one("SELECT count(*) FROM cw_audit WHERE user_id=?", (other,))[0] == 0
            db.scope(other)
            assert db.one("SELECT count(*) FROM cw_reports")[0] == 0
            assert db.run("SELECT DISTINCT user_id FROM cw_audit").fetchall() == [(other,)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert sum(pool.map(reserve, range(6))) == 3
    print("PostgreSQL checks passed: migration replay, legacy data, non-owner role, RLS, "
          "two accounts, session cookie, timeouts and atomic counters.")


def main():
    if not __debug__:
        raise RuntimeError("Run tests without Python optimization")
    binary = Path(os.getenv("PGBIN", ""))
    with tempfile.TemporaryDirectory(prefix="cw_test_") as folder:
        data = Path(folder) / "data"
        pwfile = Path(folder) / "initial"
        password = secrets.token_hex(24)
        pwfile.write_text(password, encoding="ascii")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        def run(tool, *args):
            subprocess.run([str(binary / tool), "-D", str(data), *args], check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                           stdout=subprocess.DEVNULL)

        run("initdb", "-U", "test_owner", "-A", "scram-sha-256", "--no-locale", "-E", "UTF8",
            "--pwfile=" + str(pwfile))
        pwfile.unlink()
        options = f"-h 127.0.0.1 -p {port}"
        if os.name != "nt":
            options += f" -k '{folder}'"
        run("pg_ctl", "-l", str(Path(folder) / "server.log"), "-o", options, "-w", "start")
        try:
            verify(port, password)
        finally:
            run("pg_ctl", "-m", "fast", "-w", "stop")


if __name__ == "__main__":
    main()
