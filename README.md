# Churnwise | Customer Churn Prediction

[Open the dashboard](https://customer-churn-prediction-yn6s.onrender.com/)

Explore 7,032 historical telco customers, compare alternative contracts, rank a CSV by predicted churn risk and review precision versus recall at different outreach thresholds. Use the sample CSV from Batch analysis. Send only de-identified data. The app processes rows in memory and saves only requested summaries. Sign up with a username and a passphrase, then store the one-time recovery code in a password manager. Sign in to open the same private report history on other devices. Public analytics and scoring do not need an account.

## Using the analysis

1. Filter Overview by contract and internet service. Group the selection by payment method or tenure. Export the table with the filters included.
2. Set an outreach cutoff in Model quality. The confusion matrix updates immediately. The lift table shows how many departures appear in the highest-scoring groups on the holdout. The calibration table compares scores to actual rates.
3. Enter a profile in Predict churn or import the sample CSV in Batch analysis. For accounts without internet, set internet add-ons to `No internet service`. For accounts without phone service, use `No phone service` for MultipleLines. The limit is 2,000 records and 1.5 MB per file. Use the original CSV row numbers for reconciliation.
4. Filter the outreach list to flagged customers. Sort by risk, monthly bill or risk multiplied by the bill. Export includes every matching page. The weighted bill is a ranking aid, not a forecast of lost revenue.
5. Save summary records the entire analysis, even if the outreach list is filtered. Download backup in Saved reports exports a JSON copy of the displayed history (up to the latest 1,000 summaries). Store it privately. Restore from file reads it into memory in the signed-in tab until reload or logout. Restored copies carry a source label and never overwrite server records. The original customer rows are not included.

## Run locally

Use Python 3.13 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python app.py
```

Open http://127.0.0.1:5050. Development uses SQLite in instance/. For Render use Gunicorn with `gunicorn app:app`, apply the steps below and provide a pooled TLS DATABASE_URL via Render secrets. Scoring remains independent of database availability.

## Reproduce the model

Install requirements-training.txt and run `python train_model.py`. Commit model.json and analytics.json together after reviewing validation metrics and updating the version for changed models. Serving uses exported logistic regression coefficients. Row IDs and demographic features are excluded. The split is stratified with seed 42. On 1,407 holdout records ROC AUC is 0.839, average precision 0.655 and Brier score 0.139. Tenure is limited to 1–72 months. Scenarios show associations only. Validate on current data before operational decisions.

## Authentication and privacy

- Open the username in the header to check recent activity and active sessions, change the password, sign out other devices, or delete the account. Password changes and recovery invalidate previous sessions and recovery codes. There is no email reset. If both the password and recovery code are lost, account recovery is unavailable.
- Passwords are hashed with Argon2id. Random session tokens and recovery codes are stored as digests. Hosted cookies use the __Host- prefix, HttpOnly, Secure and SameSite Strict. Sessions expire after 45 minutes without private activity or 12 hours total. The server limits concurrent sessions to eight.
- State changes require same-origin JSON with a custom request header. Private requests also require a session-specific CSRF token. All report queries restrict ownership using the authenticated account. PostgreSQL additionally enforces row security on reports and activity.
- The server saves requested summary statistics and up to 50 recent security and report events per account. The account view shows the latest 15. Deleting the account cascades to its sessions, events and reports. It cannot erase previously exported files, provider backups or provider logs.
- Previous anonymous browser reports are left in the legacy reports table. They are never assigned automatically to a new account. The signed-in interface can open saved JSON files locally. Existing backups are plain files, so store them privately.

## Hosted database setup

1. Use an empty PostgreSQL database or the existing Churnwise database. Create a non-owner login role named churn_app without superuser or BYPASSRLS privileges. Keep the owner credentials out of the service.
2. As owner, apply accounts.sql followed by policies.sql together in one transaction. The policy migration runs once. The old schema.sql is for the legacy anonymous version only.
3. Set DATABASE_URL to the pooled connection for churn_app. PostgreSQL uses certificate and hostname verification. Render supplies RENDER and RENDER_EXTERNAL_HOSTNAME. Check the origin configuration before adding a custom domain.
4. Install requirements.txt and start with gunicorn app:app. Check /healthz, /readyz and a synthetic sign-up, save, sign-in and deletion. Verify row_security_active for cw_reports and cw_audit as the runtime role. Never use an owner connection in the web process.

## Monitoring and recovery

- /healthz is liveness only. It checks the loaded process without waking Neon. /readyz checks connectivity to all account tables on demand. It returns 503 on database failure and caches results briefly. Avoid external keep-alive traffic on free plans.
- Render Metrics tracks resource usage. In the Render log explorer, filter the application stream by level, endpoint or event. Application request logs use route names, durations, response codes and request IDs. They omit bodies, passwords, cookies, identifiers and query strings. Correlate requests with X-Request-ID. Investigate sustained errors, rate limits or response times over 2 seconds.
- On authentication or storage failures check /readyz, the active release, Neon quotas, TLS settings and role grants. Preserve access restrictions during outages. If needed, redeploy the last working account-enabled version. Older anonymous builds are incompatible with account history.
- Public demo guardrails include per-process request limits and persistent account throttling. Free hosting can sleep, throttle or reach quotas. The site does not provide continuous external paging. Assess centralized rate limiting, MFA, privacy obligations, dependency maintenance and load capacity before accepting sensitive customer data.
- For independent backups use pg_dump with a direct connection supplied securely through libpq and store dumps privately. Restore into an empty recovery database. Confirm owner roles, policies, report counts and session invalidation before switching the service. Never commit credentials or dumps.
