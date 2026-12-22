"""Lightweight inference API. No model training or deserialization of Python objects."""
import csv
import io
import json
import os
from accounts import accounts
from operations import ops
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from scoring import ROOT, FIELDS, OPTIONS, NUMBERS, EXAMPLE, BANDS, load_model, validate, score

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=2_000_000, DATABASE_URL=os.getenv("DATABASE_URL"),
                  DB_PATH=ROOT / "instance" / "local.sqlite")
MODEL = load_model()
ANALYTICS = json.loads((ROOT / "analytics.json").read_text())
app.config.update(HOSTED=bool(os.getenv("RENDER")), MODEL_VERSION=MODEL["version"])
if os.getenv("RENDER_EXTERNAL_HOSTNAME"):
    app.config["SITE_ORIGIN"] = "https://" + os.environ["RENDER_EXTERNAL_HOSTNAME"]


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.get("/")
def home():
    return render_template("home.html")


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


@app.post("/api/score")
def score_api():
    try:
        return jsonify(calculate(request.get_json()))
    except (ValueError, csv.Error) as exc:
        return jsonify(error=str(exc)), 400


app.config["CALCULATE"] = calculate
app.register_blueprint(ops)
app.register_blueprint(accounts)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
