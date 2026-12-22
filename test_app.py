import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from app import app, EXAMPLE, MODEL, RATE, score
from scoring import features


class TestApp(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.previous = app.config.copy()
        self.addCleanup(app.config.update, self.previous)
        app.config.update(TESTING=True, DATABASE_URL=None, DB_PATH=Path(self.temp.name)/"data.db")
        self.client = app.test_client()
        RATE.clear()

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
        r = self.client.post("/api/reports", json={"customer": EXAMPLE})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.client.get("/api/reports").json["reports"]), 1)
        self.assertNotIn("Contract", r.text)
        self.assertEqual(app.test_client().get("/api/reports").json["reports"], [])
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
        with patch("app.connect", side_effect=RuntimeError("test outage")) as connect:
            self.assertEqual(self.client.get("/api/reports").json, {"reports": []})
            connect.assert_not_called()
            self.assertEqual(self.client.post("/api/reports", json={"customer": EXAMPLE}).status_code, 503)
            self.assertEqual(self.post().status_code, 200)
            self.assertEqual(self.client.get("/healthz").status_code, 200)

    def test_csv_limits_and_cutoff(self):
        header, first, second = self.client.get("/example.csv").text.splitlines()
        csv = "\n".join([header] + [first, second]*1000)
        result = self.client.post("/api/score", json={"csv": csv, "threshold": 70}).json
        self.assertEqual(len(result["results"]), 2000)
        self.assertEqual(result["summary"]["flagged"], 0)
        self.assertEqual(result["results"][0]["row"], 2)
        for t in (0, 100, 1.1, "30", True):
            self.assertEqual(self.client.post("/api/score", json={"customer": EXAMPLE, "threshold": t}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
