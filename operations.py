"""Bounded request counters, liveness, readiness and privacy-conscious telemetry."""
import json
import ipaddress
import secrets
import time
from collections import OrderedDict
from threading import Lock

from flask import Blueprint, current_app, g, jsonify, request

from storage import transaction
from limits import rejected
from validation import AUTH_BYTES

ops = Blueprint("ops", __name__)
RATE = OrderedDict()
LOCK = Lock()
READY = {"checked": float("-inf"), "ok": False}
START = time.monotonic()


def too_many(key, maximum, period):
    bucket = (key, int(time.monotonic() // period))
    with LOCK:
        count = RATE[bucket] = RATE.get(bucket, 0) + 1
        if len(RATE) > 4096:
            RATE.popitem(last=False)
    return count > maximum


# Anonymous access is explicit. Private handlers must use the session decorator.
PUBLIC_ENDPOINTS = frozenset({
    "home", "static", "overview", "example", "score_api", "ops.health", "ops.ready",
    "accounts.authenticate", "accounts.session_info",
})


def source_address():
    # Only Render's ingress is trusted to append the nearest hop. Never trust arbitrary
    # forwarded chains on a directly exposed local server. IP is a budget, not identity.
    peer = request.remote_addr or "unknown"
    if current_app.config["HOSTED"] and request.access_route:
        try:
            return ipaddress.ip_address(request.access_route[-1].strip()).compressed
        except ValueError:
            pass
    return peer


@ops.before_app_request
def guard():
    g.started = time.monotonic()
    g.trace = secrets.token_hex(10)
    handler = current_app.view_functions.get(request.endpoint)
    if handler is None:
        return  # Flask handles unknown routes and unsupported methods.
    if request.endpoint not in PUBLIC_ENDPOINTS and not getattr(handler, "requires_session", False):
        return jsonify(error="Access denied."), 403
    if not request.path.startswith("/api/") and request.path != "/readyz":
        return
    if request.method in {"POST", "DELETE"}:
        # No CORS. A custom header forces a browser preflight across origins.
        expected = current_app.config.get("SITE_ORIGIN") or request.host_url.rstrip("/")
        if (request.headers.get("X-Churnwise") != "1" or
                request.headers.get("Origin", expected) != expected or
                request.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
            return jsonify(error="Open the app directly and try again."), 403
        if not request.is_json:
            return jsonify(error="Expected JSON."), 415
        if request.path.startswith("/api/auth/") and (request.content_length or 0) > AUTH_BYTES:
            return jsonify(error="Request too large."), 413

    ip = source_address()
    category, maximum, period = "api", 180, 60
    if request.endpoint == "accounts.authenticate":
        if request.path.endswith("signup"):
            category, maximum, period = "signup", 5, 900
        elif request.path.endswith("/recover"):
            category, maximum, period = "recovery", 8, 900
        else:
            category, maximum, period = "credentials", 15, 60
    elif request.endpoint in {"accounts.manage", "accounts.logout"}:
        category, maximum = "changes", 15
    elif request.endpoint in {"accounts.reports", "accounts.delete_report"}:
        category, maximum = "reports", 45
    elif request.endpoint == "score_api":
        category, maximum = "scores", 40
    if too_many((ip, category), maximum, period):
        return rejected(period)
    if category in {"signup", "recovery", "credentials", "changes", "reports"}:
        g.request_budget = (category, ip, maximum, period)


@ops.after_app_request
def observe(response):
    response.headers.update({
        "Cache-Control": "private, no-store",
        "Content-Security-Policy": "default-src 'self'; style-src 'self'; style-src-attr 'none'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'self'",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        "X-Request-ID": g.get("trace", "-"),
    })
    if current_app.config["HOSTED"]:
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    if request.endpoint not in {"static", "ops.health"} and not current_app.testing:
        elapsed = round(1000*(time.monotonic() - g.get("started", time.monotonic())))
        level = "error" if response.status_code >= 500 else "warning" if response.status_code >= 400 or elapsed > 2000 else "info"
        print(json.dumps(dict(level=level, trace=g.get("trace"), endpoint=request.endpoint or "unknown",
                              method=request.method, status=response.status_code, ms=elapsed,
                              event=g.get("event", "request"))), flush=True)
    return response


@ops.get("/healthz")
def health():
    return jsonify(status="ok", version=current_app.config["MODEL_VERSION"],
                   storage="postgres" if current_app.config["DATABASE_URL"] else
                   ("unconfigured" if current_app.config["HOSTED"] else "local"))


@ops.get("/readyz")
def ready():
    # On-demand check only. Do not use this to prevent the free service from sleeping.
    if current_app.testing or time.monotonic() - READY["checked"] > (60 if READY["ok"] else 10):
        try:
            with transaction() as db:
                for table in ("cw_users", "cw_sessions", "cw_reports", "cw_audit", "cw_request_windows"):
                    db.run(f"SELECT 1 FROM {table} LIMIT 0")
            ok = True
        except Exception:
            ok = False
        READY.update(checked=time.monotonic(), ok=ok)
    if not READY["ok"]:
        return jsonify(status="degraded"), 503
    return jsonify(status="ready", uptime_seconds=int(time.monotonic()-START))
