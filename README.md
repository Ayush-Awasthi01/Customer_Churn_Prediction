# Churnwise | Customer Churn Prediction

[Open the dashboard](https://customer-churn-prediction-yn6s.onrender.com/)

Explore 7,032 historical telco customers, compare alternative contracts, rank a CSV by predicted churn risk and review precision versus recall at different outreach thresholds. Use the sample CSV from Batch analysis. Send only de-identified data. The app processes rows in memory and saves only requested summaries. Browser cookies control access to the latest 50 summaries. Export before switching devices.

## Using the analysis

1. Filter Overview by contract and internet service. Group the selection by payment method or tenure. Export the table with the filters included.
2. Set an outreach cutoff in Model quality. The confusion matrix updates immediately. The lift table shows how many departures appear in the highest-scoring groups on the holdout. The calibration table compares scores to actual rates.
3. Enter a profile in Predict churn or import the sample CSV in Batch analysis. For accounts without internet, set internet add-ons to `No internet service`. For accounts without phone service, use `No phone service` for MultipleLines. The limit is 2,000 records and 1.5 MB per file. Use the original CSV row numbers for reconciliation.
4. Filter the outreach list to flagged customers. Sort by risk, monthly bill or risk multiplied by the bill. Export includes every matching page. The weighted bill is a ranking aid, not a forecast of lost revenue.
5. Save summary records the entire analysis, even if the outreach list is filtered. Download backup in Saved reports exports a JSON copy of the displayed history (up to the latest 1,000 summaries). Store it privately. Restore from file reads it into this browser only. Restored copies carry a source label and never overwrite server records. The original customer rows are not included.

## Run locally

Use Python 3.13 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python app.py
```

Open http://127.0.0.1:5050. Development uses SQLite in instance/. For Render use Gunicorn with `gunicorn app:app`, apply schema.sql once to PostgreSQL and provide a pooled TLS DATABASE_URL via Render secrets. Check /healthz and exercise saved reports separately. Scoring remains independent of database availability.

## Reproduce the model

Install requirements-training.txt and run `python train_model.py`. Commit model.json and analytics.json together after reviewing validation metrics and updating the version for changed models. Serving uses exported logistic regression coefficients. Row IDs and demographic features are excluded. The split is stratified with seed 42. On 1,407 holdout records ROC AUC is 0.839, average precision 0.655 and Brier score 0.139. Tenure is limited to 1–72 months. Scenarios show associations only. Validate on current data before operational decisions.

## Operations

The public demo uses browser-specific summaries. Add authenticated accounts, retention controls, centralized rate limiting and monitoring before processing sensitive business data. Free hosting can sleep or reach usage limits. For independent backups, use pg_dump with a direct connection supplied securely through libpq and store dumps privately. Use pg_restore into an empty recovery database, verify report counts and test browser access before switching the service. Never commit credentials or dumps.
