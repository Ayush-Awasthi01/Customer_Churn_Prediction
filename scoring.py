"""Shared, versioned feature contract for training, form and CSV scoring."""
import json
import math
from pathlib import Path
from validation import InvalidInput, fields

ROOT = Path(__file__).resolve().parent
BANDS = [f"{m} - {m+11}" for m in range(1, 73, 12)]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
YES_NO = ["No", "Yes"]
OPTIONS = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    "PaperlessBilling": YES_NO,
    "InternetService": ["Fiber optic", "DSL", "No"],
    "PhoneService": YES_NO,
    "MultipleLines": [*YES_NO, "No phone service"],
    **{k: [*YES_NO, "No internet service"] for k in ADDONS}
}
NUMBERS = {"tenure": (1, 72), "MonthlyCharges": (0, 1000), "TotalCharges": (0, 72000)}
FIELDS = [*NUMBERS, *OPTIONS]
EXAMPLE = dict(zip(FIELDS, [8, 84.5, 672, "Month-to-month", "Electronic check", "Yes",
                             "Fiber optic", "Yes", "No", "No", "Yes", "No", "No", "Yes", "No"], strict=True))


def validate(row):
    fields(row, FIELDS)
    result = {}
    for key, (lo, hi) in NUMBERS.items():
        if type(row[key]) not in (float, int, str) or len(str(row[key])) > 64:
            raise InvalidInput(f"Enter a number for {key}.")
        try:
            value = float(str(row[key]).strip())
        except ValueError:
            raise InvalidInput(f"Enter a number for {key}.") from None
        if not lo <= value <= hi or (key == "tenure" and not value.is_integer()):
            raise InvalidInput(f"Check {key} ({lo} to {hi}, whole months for tenure).")
        result[key] = value
    for key, choices in OPTIONS.items():
        if not isinstance(row[key], str) or len(row[key]) > 64:
            raise InvalidInput(f"Choose a listed option for {key}.")
        value = row[key].strip().casefold()
        valid = choices
        if key in ADDONS:
            valid = choices[2:] if result["InternetService"] == "No" else YES_NO
        if key == "MultipleLines":
            valid = choices[2:] if result["PhoneService"] == "No" else YES_NO
        match = next((v for v in valid if v.casefold() == value), None)
        if not match:
            raise InvalidInput(f"{key} must be one of {', '.join(valid)}.")
        result[key] = match
    return result


def features(row):
    band = BANDS[(int(row["tenure"]) - 1) // 12]
    return {**{f"{key}_{row[key]}": 1 for key in OPTIONS}, f"tenure_group_{band}": 1,
            "MonthlyCharges": row["MonthlyCharges"], "TotalCharges": math.log1p(row["TotalCharges"])}


def score(row, model):
    x = features(row)
    terms = {key: (x.get(key, 0) - mean) * weight for key, (mean, weight) in model["terms"].items()}
    probability = 1 / (1 + math.exp(-(model["intercept"] + sum(terms.values()))))
    grouped = {}
    for key, value in terms.items():
        field = key.split("_")[0]
        grouped[field] = grouped.get(field, 0) + value
    return probability, sorted(grouped.items(), key=lambda pair: -abs(pair[1]))


def load_model():
    return json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
