import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from app import app, EXAMPLE, MODEL
from operations import RATE
from scoring import features
from storage import transaction

PASSPHRASE = "Example credentials for tests only 42"

def register(client, name):
    response = client.post("/api/auth/signup", json={"username": name, "password": PASSPHRASE})
    assert response.status_code == 201, response.text
    client.environ_base["HTTP_X_CSRF_TOKEN"] = response.json["csrf"]
    return response.json


class TestApp(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.previous = app.config.copy()
        self.addCleanup(app.config.update, self.previous)
        app.config.update(TESTING=True, HOSTED=False, SITE_ORIGIN=None, DATABASE_URL=None, DB_PATH=Path(self.temp.name)/"data.db")
        self.client = self.browser()
        RATE.clear()

    def browser(self):
        client = app.test_client()
        client.environ_base["HTTP_X_CHURNWISE"] = "1"
        return client

    def post(self, **fields):
        return self.client.post("/api/score", json={"customer": {**EXAMPLE, **fields}})

    def test_boundaries(self):
        for month in range(1, 73):
            start = ((month-1)//12)*12+1
            self.assertIn(f"tenure_group_{start} - {start+11}", features(dict(EXAMPLE, tenure=month)))
        self.assertFalse(any(k.startswith(("Unnamed", "gender", "SeniorCitizen")) for k in MODEL["terms"]))

    def test_scoring(self):
        self.assertAlmostEqual(self.post().json["summary"]["mean_risk"], .615531, places=5)
        self.assertLess(self.post(Contract="Two year").json["summary"]["mean_risk"], .4)
        for changes in [dict(tenure=0), dict(tenure=12.5), dict(MonthlyCharges="nan"),
                        dict(InternetService="No"), dict(PhoneService="No"), dict(Contract="Unknown")]:
            self.assertEqual(self.post(**changes).status_code, 400)

    def test_upload(self):
        csv = self.client.get("/example.csv").text
        def upload(s):
            return self.client.post("/api/score", json={"csv": s, "threshold": 30})
        rows = upload(csv).json["results"]
        self.assertEqual(len(rows), 2)
        self.assertGreater(rows[0]["risk"], rows[1]["risk"])
        self.assertEqual(upload(csv.replace("Two year", "unknown")).status_code, 400)
        self.assertEqual(upload("x,y").status_code, 400)
        self.assertEqual(upload(csv+csv.splitlines(True)[1]*1999).status_code, 400)

    def test_history(self):
        register(self.client, "owner")
        r = self.client.post("/api/reports", json={"customer": EXAMPLE})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.client.get("/api/reports").json["reports"]), 1)
        self.assertNotIn("Contract", r.text)
        self.assertEqual(app.test_client().get("/api/reports").status_code, 401)
        self.assertEqual(self.client.post("/api/reports", data="x").status_code, 415)

    def test_aggregates(self):
        data = self.client.get("/api/overview").json
        self.assertEqual(sum(r["n"] for r in data["segments"]), 7032)
        self.assertEqual(sum(r["lost"] for r in data["segments"]), 1869)
        self.assertEqual(sum(data["metrics"]["thresholds"]["50"]), 1407)
        m = data["metrics"]
        self.assertEqual(sum(row["count"] for row in m["calibration"]), m["test"])
        self.assertEqual(round(sum(row["actual"]*row["count"] for row in m["calibration"])), 374)
        for row in m["outreach"]:
            self.assertLessEqual(row["found"], min(row["contacts"], row["total"]))

    def test_outage(self):
        register(self.client, "tester")
        with patch("storage.connect", side_effect=RuntimeError("test outage")) as connect:
            self.assertEqual(self.browser().get("/api/reports").status_code, 401)
            connect.assert_not_called()
            self.assertEqual(self.client.post("/api/reports", json={"customer": EXAMPLE}).status_code, 503)
            self.assertEqual(self.post().status_code, 200)
            self.assertEqual(self.client.get("/healthz").status_code, 200)
            self.assertEqual(self.client.get("/readyz").status_code, 503)

    def test_csv_limits_and_cutoff(self):
        header, first, second = self.client.get("/example.csv").text.splitlines()
        csv = "\n".join([header] + [first, second]*1000)
        result = self.client.post("/api/score", json={"csv": csv, "threshold": 70}).json
        self.assertEqual(len(result["results"]), 2000)
        self.assertEqual(result["summary"]["flagged"], 0)
        self.assertEqual(result["results"][0]["row"], 2)
        for t in (0, 100, 1.1, "30", True):
            self.assertEqual(self.client.post("/api/score", json={"customer": EXAMPLE, "threshold": t}).status_code, 400)


    def test_private_reports(self):
        first = register(self.client, "owner")
        payload = {"customer": EXAMPLE, "user_id": "ignored"}
        self.assertEqual(self.client.post("/api/reports", json=payload).status_code, 400)
        report = self.client.post("/api/reports", json={"customer": EXAMPLE}).json["reports"][0]
        other = self.browser()
        register(other, "guest")
        self.assertEqual(other.get("/api/reports").json["reports"], [])
        path = "/api/reports/" + report["id"]
        self.assertEqual(other.delete(path, json={}).status_code, 404)
        self.assertEqual(self.client.get("/api/account").json["reports"], 1)
        self.assertEqual(self.client.delete(path, json={}).status_code, 200)
        self.assertEqual(self.client.get("/api/reports").json["reports"], [])
        self.assertNotIn("recovery", self.client.get("/api/auth/session").json)
        with app.app_context(), transaction() as db:
            stored = db.one("SELECT password_hash,recovery_hash FROM cw_users WHERE username=?", ("owner",))
            self.assertTrue(stored[0].startswith("$argon2id$"))
            self.assertNotEqual(stored[1], first["recovery"])

    def test_auth_lifecycle(self):
        owner = register(self.client, "Owner")
        self.client.post("/api/reports", json={"customer": EXAMPLE})
        c = self.browser()
        auth = {"username": "owner", "password": PASSPHRASE}
        self.assertEqual(c.post("/api/auth/signup", json=auth).status_code, 409)
        self.assertEqual(c.post("/api/auth/login", json={**auth, "password": "bad"}).status_code, 401)
        login = c.post("/api/auth/login", json=auth).json
        c.environ_base["HTTP_X_CSRF_TOKEN"] = login["csrf"]
        self.assertEqual(len(c.get("/api/reports").json["reports"]), 1)
        self.assertEqual(c.get("/api/account").json["sessions"], 2)
        self.assertEqual(c.post("/api/auth/revoke", json={}).status_code, 200)
        self.assertEqual(self.client.get("/api/account").status_code, 401)
        changed = c.post("/api/auth/password", json={"current": PASSPHRASE, "password": PASSPHRASE+"x"})
        self.assertEqual(changed.status_code, 200)
        self.assertNotEqual(changed.json["csrf"], login["csrf"])
        self.assertEqual(c.get("/api/reports").status_code, 403)
        reset = dict(auth, code=owner["recovery"])
        self.assertEqual(self.client.post("/api/auth/recover", json=reset).status_code, 401)
        reset["code"] = changed.json["recovery"]
        new = self.client.post("/api/auth/recover", json=reset)
        self.assertEqual(new.status_code, 200)
        self.assertEqual(c.get("/api/account").status_code, 401)
        self.assertEqual(c.post("/api/auth/recover", json=reset).status_code, 401)
        self.client.environ_base["HTTP_X_CSRF_TOKEN"] = new.json["csrf"]
        self.assertEqual(self.client.post("/api/auth/logout", json={}).status_code, 200)
        self.assertEqual(self.client.get("/api/account").status_code, 401)

    def test_account_removal(self):
        register(self.client, "owner")
        self.client.post("/api/reports", json={"customer": EXAMPLE})
        data = {"current": PASSPHRASE, "confirm": "other"}
        self.assertEqual(self.client.post("/api/auth/delete", json=data).status_code, 400)
        data["confirm"] = "owner"
        self.assertEqual(self.client.post("/api/auth/delete", json=data).status_code, 200)
        with app.app_context(), transaction() as db:
            for table in ("cw_users", "cw_reports", "cw_sessions", "cw_audit"):
                self.assertEqual(db.one(f"SELECT count(*) FROM {table}")[0], 0)

    def test_security_controls(self):
        self.assertEqual(app.test_client().post("/api/auth/signup", json={}).status_code, 403)
        self.assertEqual(self.client.post("/api/auth/login", headers={"Origin": "https://example.net"},
                                          json={}).status_code, 403)
        self.assertEqual(self.client.post("/api/auth/signup", json={"username":"test","password":"tiny"}).status_code,400)
        register(self.client,"owner")
        self.assertEqual(self.client.post("/api/reports", headers={"X-CSRF-Token":"bad"},
                                          json={"customer": EXAMPLE}).status_code,403)
        self.assertEqual(self.client.get("/readyz").status_code, 200)
        with patch("accounts.now", return_value=9999999999):
            self.assertEqual(self.client.get("/api/reports").status_code, 401)

    def test_rate_limits(self):
        for _ in range(5):
            self.client.post("/api/auth/signup", json={})
        self.assertEqual(self.client.post("/api/auth/signup",json={}).status_code, 429)


if __name__ == "__main__":
    unittest.main()
