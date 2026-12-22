"""Lightweight inference API. No model training or deserialization of Python objects."""
import csv
import hashlib
import io
import json
import os
import re
import secrets
import sqlite3
import ssl
import time
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from threading import Lock

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from scoring import ROOT, FIELDS, OPTIONS, NUMBERS, EXAMPLE, BANDS, load_model, validate, score

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=2_000_000, DATABASE_URL=os.getenv("DATABASE_URL"),
                  DB_PATH=ROOT / "instance" / "local.sqlite")
MODEL = load_model()
ANALYTICS = json.loads((ROOT / "analytics.json").read_text())
RATE = OrderedDict()
LOCK = Lock()


@app.before_request
def limit():
    if request.path not in ("/api/score", "/api/reports"):
        return
    ip = request.remote_addr or "local"
    if os.getenv("RENDER"):
        ip = request.access_route[-1] if request.access_route else ip
    minute = int(time.monotonic() // 60)
    with LOCK:
        key = (ip, minute)
        RATE[key] = RATE.get(key, 0) + (5 if request.path == "/api/reports" else 1)
        if len(RATE) > 4096:
            RATE.popitem(last=False)
        if RATE[key] > 120:
            return jsonify(error="Too many requests. Try again in a minute."), 429


@app.after_request
def headers(response):
    response.headers.update({
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'self'",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()"})
    return response


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.get("/")
def home():
    return render_template("home.html")


@app.get("/healthz")
def health():
    return jsonify(status="ok", version=MODEL["version"], storage="postgres" if app.config["DATABASE_URL"] else
                   ("unconfigured" if os.getenv("RENDER") else "local"))


@app.get("/api/overview")
def overview():
    return jsonify(**ANALYTICS, options=OPTIONS, numbers=NUMBERS, example=EXAMPLE,
                   bands=BANDS, version=MODEL["version"])


@app.get("/example.csv")
def example():
    file = io.StringIO()
    writer = csv.DictWriter(file, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerow(EXAMPLE)
    writer.writerow(dict(EXAMPLE, tenure=62, Contract="Two year", TotalCharges=5140, TechSupport="Yes"))
    return file.getvalue(), {"Content-Type": "text/csv", "Content-Disposition": "attachment; filename=customers.csv"}


def parse_batch(data):
    if not isinstance(data, str):
        raise ValueError("Choose a UTF-8 CSV file.")
    reader = csv.DictReader(io.StringIO(data.lstrip("\ufeff")), strict=True)
    names = reader.fieldnames or []
    if len(names) != len(set(names)) or len(names) > 60 or not set(FIELDS).issubset(names):
        raise ValueError("Check the headers against the sample CSV. All fields are required.")
    rows = []
    for i, row in enumerate(reader, 2):
        if i > 2001:
            raise ValueError("Split the upload into files of up to 2,000 customers.")
        if None in row or None in row.values():
            raise ValueError(f"Row {i} has the wrong column count.")
        try:
            rows.append(validate(row))
        except ValueError as exc:
            raise ValueError(f"Row {i} • {exc}") from None
    if not rows:
        raise ValueError("Add at least one customer.")
    return rows


def calculate(body):
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object.")
    threshold = body.get("threshold", 50)
    if type(threshold) is not int or not 1 <= threshold <= 99:
        raise ValueError("Threshold must be a whole percent from 1 to 99.")
    batch = "csv" in body
    rows = parse_batch(body["csv"]) if batch else [validate(body.get("customer"))]
    results = []
    for i, row in enumerate(rows):
        p, effects = score(row, MODEL)
        results.append(dict(row=i+2, risk=p, flagged=p >= threshold/100, charge=row["MonthlyCharges"],
                            contract=row["Contract"], factor=effects[0][0]))
    results.sort(key=lambda x: -x["risk"])
    summary = dict(kind="batch" if batch else "single", customers=len(rows),
                   flagged=sum(r["flagged"] for r in results),
                   mean_risk=sum(r["risk"] for r in results)/len(rows), threshold=threshold)
    output = dict(summary=summary, results=results)
    if not batch:
        row = rows[0]
        output["drivers"] = effects[:5]
        alternatives = [("Contract", c) for c in OPTIONS["Contract"] if c != row["Contract"]]
        if row["TechSupport"] == "No":
            alternatives.append(("TechSupport", "Yes"))
        if row["OnlineSecurity"] == "No":
            alternatives.append(("OnlineSecurity", "Yes"))
        output["scenarios"] = [[k, v, score({**row, k: v}, MODEL)[0]] for k, v in alternatives]
    return output


def connect():
    if app.config["DATABASE_URL"]:
        import psycopg2
        # Verify the server identity against the system CA bundle.
        return psycopg2.connect(app.config["DATABASE_URL"], connect_timeout=8,
                                sslmode="verify-full", sslrootcert=ssl.get_default_verify_paths().cafile or "system")
    if os.getenv("RENDER"):
        raise RuntimeError("Persistent storage not configured")
    path = app.config["DB_PATH"]
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript((ROOT / "schema.sql").read_text())
    return db


def history(summary):
    token = request.cookies.get("churn_browser", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        if not summary:
            # A new browser cannot have any matching records. Leave Neon asleep.
            return jsonify(reports=[])
        token = secrets.token_urlsafe(32)
    owner = hashlib.sha256(token.encode()).hexdigest()
    cols = "id,created_at,version,kind,customers,flagged,mean_risk,threshold"
    with closing(connect()) as db, db, closing(db.cursor()) as cur:
        def run(sql, values):
            cur.execute(sql.replace("?", "%s") if app.config["DATABASE_URL"] else sql, values)
        if summary:
            fields = [summary[k] for k in cols.split(",")[3:]]
            run(f"INSERT INTO reports (owner_hash,{cols}) VALUES (?,?,?,?,?,?,?,?,?)",
                [owner, secrets.token_hex(16), datetime.now(timezone.utc).isoformat(), MODEL["version"], *fields])
        run(f"SELECT {cols} FROM reports WHERE owner_hash=? ORDER BY created_at DESC LIMIT 50", [owner])
        reports = [dict(zip(cols.split(","), row)) for row in cur.fetchall()]
    response = jsonify(reports=reports)
    response.set_cookie("churn_browser", token, max_age=31536000, httponly=True,
                        secure=bool(os.getenv("RENDER")) or request.is_secure, samesite="Strict")
    return response


@app.route("/api/reports", methods=["GET", "POST"])
@app.post("/api/score")
def api():
    summary = None
    if request.method == "POST":
        try:
            output = calculate(request.get_json())
        except (ValueError, csv.Error) as exc:
            return jsonify(error=str(exc)), 400
        if request.path == "/api/score":
            return jsonify(output)
        summary = output["summary"]
    try:
        return history(summary)
    except Exception as exc:
        app.logger.warning("Storage unavailable (%s)", type(exc).__name__)
        return jsonify(error="Report storage unavailable. Retry later or download your results."), 503


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
