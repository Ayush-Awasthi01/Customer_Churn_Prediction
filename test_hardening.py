"""Regression checks using temporary storage and synthetic data only."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

from accounts import FAIL_WINDOW, MAX_FAILURES, IDLE, DURATION
from app import app, EXAMPLE
from limits import consume
from operations import RATE, PUBLIC_ENDPOINTS, ops, source_address
from storage import transaction
from test_app import register, PASSPHRASE
from validation import CSV_BYTES


class TestHardening(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(app.config.update, app.config.copy())
        app.config.update(TESTING=True, HOSTED=False, SITE_ORIGIN=None,
                          DATABASE_URL=None, DB_PATH=Path(folder.name) / "test.sqlite")
        self.client = app.test_client()
        self.client.environ_base["HTTP_X_CHURNWISE"] = "1"
        RATE.clear()

    def test_route_policy(self):
        for rule in app.url_map.iter_rules():
            handler = app.view_functions[rule.endpoint]
            self.assertTrue(rule.endpoint in PUBLIC_ENDPOINTS or
                            getattr(handler, "requires_session", False), rule.endpoint)
        isolated = Flask(__name__)
        isolated.config.update(TESTING=True, HOSTED=False)
        isolated.register_blueprint(ops)
        isolated.add_url_rule("/new", "new", lambda: "not reached")
        self.assertEqual(isolated.test_client().get("/new").status_code, 403)

    def test_recovery_independent_of_login_and_source(self):
        credentials = dict(username="reader", password=PASSPHRASE)
        created = register(self.client, "reader")
        def recover(code):
            return self.client.post("/api/auth/recover", json={**credentials, "code": code})
        for _ in range(MAX_FAILURES):
            self.assertEqual(recover("invalid").status_code, 401)
        RATE.clear()
        self.client.environ_base["REMOTE_ADDR"] = "192.0.2.10"
        blocked = recover(created["recovery"])
        self.assertEqual(blocked.status_code, 429)
        self.assertEqual(blocked.headers["Retry-After"], str(FAIL_WINDOW))
        self.assertEqual(self.client.post("/api/auth/login", json=credentials).status_code, 200)
        with app.app_context(), transaction() as db:
            db.run("UPDATE cw_request_windows SET expires=0")
        self.assertEqual(recover(created["recovery"]).status_code, 200)
        self.assertEqual(recover(created["recovery"]).status_code, 401)

    def test_shared_source_limit_survives_local_restart(self):
        for _ in range(5):
            RATE.clear()
            self.assertEqual(self.client.post("/api/auth/signup", json={}).status_code, 400)
        RATE.clear()
        self.assertEqual(self.client.post("/api/auth/signup", json={}).status_code, 429)

    def test_budget_expiry_and_cleanup(self):
        with app.app_context(), transaction() as db:
            self.assertTrue(consume(db, "private-test", 1, 60, at=1))
            self.assertFalse(consume(db, "private-test", 1, 60, at=60))
            self.assertTrue(consume(db, "private-test", 1, 60, at=61))
            self.assertTrue(consume(db, "second", 1, 60, at=121))
            rows = db.run("SELECT scope_hash,hits FROM cw_request_windows").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertRegex(rows[0][0], r"^[0-9a-f]{64}$")

    def test_csv_bytes_shape_and_text(self):
        sample = self.client.get("/example.csv").text
        def submit(csv):
            return self.client.post("/api/score", json={"csv": csv})
        self.assertEqual(submit("\ufeff" + sample).status_code, 200)
        for invalid in (sample + "\x00", sample + "\ufffd", sample + "\x1a",
                        "extra," + sample, sample.replace(",", ",,", 1), sample + '"bad'):
            self.assertEqual(submit(invalid).status_code, 400)
        self.assertIn("1.5 MB", submit("a" * (CSV_BYTES-1) + "é").json["error"])
        self.assertEqual(self.client.post("/api/score", json={"csv": "a"*2_000_000}).status_code, 413)

    def test_strict_json(self):
        for body in (b'{"threshold":1,"threshold":2}', b'{"customer":"\xff"}', b'[]', b'{}'):
            self.assertEqual(self.client.post("/api/score", content_type="application/json",
                                               data=body).status_code, 400)
        for extra in ({"csv": ""}, {"owner": "ignored"}, {"threshold": True},
                      {"customer": {**EXAMPLE, "extra": 1}}):
            self.assertEqual(self.client.post("/api/score", json={"customer": EXAMPLE,
                                                                    **extra}).status_code, 400)

    def test_identity_and_report_fields(self):
        self.assertEqual(self.client.post("/api/auth/signup", json=dict(
            username="reader", password=PASSPHRASE, role="admin")).status_code, 400)
        register(self.client, "reader")
        self.assertEqual(self.client.post("/api/auth/logout", json={"extra": 1}).status_code, 400)
        for path in ("?offset=0&offset=1", "?offset=-1", "?owner=reader"):
            self.assertEqual(self.client.get("/api/reports" + path).status_code, 400)
        self.assertEqual(self.client.post("/api/reports?offset=0", json={"customer": EXAMPLE}).status_code, 400)
        self.assertEqual(self.client.get("/api/reports").json["reports"], [])

    def test_idle_and_absolute_expiry(self):
        for name, changes in (("first", "last_used=0"), ("second", "expires=0")):
            register(self.client, name)
            with app.app_context(), transaction() as db:
                start, expiry = db.one("SELECT started,expires FROM cw_sessions WHERE expires>0")
                self.assertEqual(expiry-start, DURATION)
                self.assertLess(IDLE, DURATION)
                db.run("UPDATE cw_sessions SET " + changes)
            self.assertEqual(self.client.get("/api/account").status_code, 401)

    def test_browser_policy(self):
        csp = self.client.get("/").headers["Content-Security-Policy"]
        self.assertNotIn("unsafe-inline", csp)
        self.assertIn("style-src-attr 'none'", csp)
        result = self.client.options("/api/auth/login", headers={"Origin": "https://example.org"})
        self.assertNotIn("Access-Control-Allow-Origin", result.headers)
        app.config["HOSTED"] = True
        with patch("storage.connect", side_effect=RuntimeError("private details")):
            self.assertEqual(self.client.get("/readyz").status_code, 503)
        self.assertIn("Strict-Transport-Security", self.client.get("/").headers)

    def test_source_fallback(self):
        for hosted, chain, expected in [(False, "192.0.2.1", "127.0.0.1"),
                                        (True, "192.0.2.1, 192.0.2.2", "192.0.2.2"),
                                        (True, "invalid", "127.0.0.1")]:
            app.config["HOSTED"] = hosted
            with app.test_request_context("/", headers={"X-Forwarded-For": chain},
                                          environ_base={"REMOTE_ADDR": "127.0.0.1"}):
                self.assertEqual(source_address(), expected)

    def test_internal_errors_are_opaque(self):
        marker = "internal test detail"
        with self.assertLogs(app.logger) as output:
            with patch("app.score", side_effect=ValueError(marker)):
                result = self.client.post("/api/score", json={"customer": EXAMPLE})
                self.assertEqual(result.status_code, 500)
                self.assertNotIn(marker, result.text)
            with patch("storage.connect", side_effect=ValueError(marker)):
                result = self.client.post("/api/auth/signup", json={})
                self.assertEqual(result.status_code, 503)
                self.assertNotIn(marker, result.text)
        self.assertNotIn(marker, str(output.output))
