"""Account lifecycle, opaque server sessions and account-scoped report operations."""
import hashlib
import re
import secrets
import time
import unicodedata
from datetime import datetime, timezone
from functools import wraps

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from flask import Blueprint, current_app, g, jsonify, request
from werkzeug.exceptions import HTTPException

from storage import transaction
from limits import consume, rejected, shared_limit
from validation import InvalidInput, auth_fields, read_json

accounts = Blueprint("accounts", __name__)
HASHER = PasswordHasher(time_cost=3, memory_cost=32768, parallelism=1)
DUMMY = HASHER.hash(secrets.token_urlsafe(32))
DURATION = 12 * 3600
IDLE = 45 * 60
FAIL_WINDOW = 900
MAX_FAILURES = 8
COLUMNS = "id,created_at,version,kind,customers,flagged,mean_risk,threshold"


def error(message, status=400):
    return jsonify(error=message), status


def now():
    return int(time.time())


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def cookie_name():
    return "__Host-churnwise" if current_app.config["HOSTED"] else "churnwise_local"


def session_hash():
    token = request.cookies.get(cookie_name(), "")
    return digest(token) if re.fullmatch(r"[A-Za-z0-9_-]{43}", token) else None


def clear_cookie(response):
    response.delete_cookie(cookie_name(), secure=current_app.config["HOSTED"], httponly=True,
                           samesite="Strict", path="/")
    return response


def expired():
    return clear_cookie(jsonify(error="Sign in to access your private workspace.")), 401


def audited(db, user_id, action):
    g.event = action
    db.scope(user_id)
    db.run("INSERT INTO cw_audit (id,user_id,action,occurred) VALUES (?,?,?,?)",
           (secrets.token_hex(16), user_id, action, time.time_ns() // 1_000_000))
    db.run("""DELETE FROM cw_audit WHERE user_id=? AND id NOT IN
              (SELECT id FROM cw_audit WHERE user_id=? ORDER BY occurred DESC,id DESC LIMIT 50)""",
           (user_id, user_id))


def valid_password(password):
    return isinstance(password, str) and 15 <= len(password) <= 128 and len(password.strip()) >= 8


def password_matches(stored, password):
    try:
        return HASHER.verify(stored, password)
    except VerifyMismatchError:
        return False


def field(data, key):
    value = data.get(key)
    if not isinstance(value, str) or len(value) > 256 or not value.isprintable():
        raise InvalidInput("Check the submitted fields.")
    return unicodedata.normalize("NFC", value)


def database_route(func):
    @wraps(func)
    def wrapped(*args, **kwargs):
        try:
            if g.get("request_budget") and request.endpoint != "accounts.logout":
                limited = shared_limit()
                if limited is not None:
                    return limited
            with transaction() as db:
                return func(db, *args, **kwargs)
        except HTTPException:
            raise
        except InvalidInput as exc:
            return error(str(exc))
        except Exception as exc:
            # Avoid request bodies, driver details, credentials or bound parameters in logs.
            current_app.logger.warning("Account operation unavailable (%s)", type(exc).__name__)
            return error("Account storage is temporarily unavailable. Please try again.", 503)
    return wrapped


def private(func):
    @wraps(func)
    def protected(*args, **kwargs):
        token = session_hash()
        if not token:
            return expired()

        @database_route
        def authorized(db):
            ts = now()
            row = db.one("""SELECT u.id,u.username,s.csrf,s.last_used,s.expires
                          FROM cw_sessions s JOIN cw_users u ON u.id=s.user_id
                          WHERE s.token_hash=? AND s.expires>? AND s.last_used>?""",
                         (token, ts, ts-IDLE))
            if not row:
                return expired()
            uid, name, csrf, last_used, expires = row
            # Require the session in the active tab, even on report reads.
            if request.endpoint != "accounts.session_info":
                given = request.headers.get("X-CSRF-Token", "")
                if not secrets.compare_digest(given.encode(), csrf.encode()):
                    return error("Your session changed. Refresh the page.", 403)
            if ts-last_used >= 60 and request.endpoint != "accounts.session_info":
                db.run("UPDATE cw_sessions SET last_used=? WHERE token_hash=?", (ts, token))
                last_used = ts
            db.scope(uid)
            g.user_id, g.username, g.token = uid, name, token
            g.csrf, g.expires = csrf, min(expires, last_used+IDLE)
            return func(db, *args, **kwargs)
        return authorized()
    protected.requires_session = True
    return protected


def issue_session(db, uid, name, action, recovery=None):
    ts = now()
    token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
    db.run("DELETE FROM cw_sessions WHERE expires<=? OR (user_id=? AND last_used<=?)", (ts, uid, ts-IDLE))
    db.run("""DELETE FROM cw_sessions WHERE user_id=? AND token_hash NOT IN
              (SELECT token_hash FROM cw_sessions WHERE user_id=? ORDER BY started DESC LIMIT 7)""", (uid, uid))
    db.run("""INSERT INTO cw_sessions(token_hash,user_id,csrf,started,last_used,expires)
              VALUES (?,?,?,?,?,?)""", (digest(token), uid, csrf, ts, ts, ts+DURATION))
    audited(db, uid, action)
    payload = dict(username=name, csrf=csrf, expires=ts+IDLE)
    if recovery:
        payload["recovery"] = recovery
    response = jsonify(**payload)
    response.set_cookie(cookie_name(), token, max_age=DURATION, httponly=True,
                        secure=current_app.config["HOSTED"], samesite="Strict", path="/")
    return response


def failed(db, uid, failures, start, reason):
    ts = now()
    if start <= ts-FAIL_WINDOW:
        failures, start = 0, ts
    db.run("UPDATE cw_users SET failures=?,first_failure=? WHERE id=?", (failures+1, start, uid))
    audited(db, uid, reason)


def throttled(failures, first):
    return failures >= MAX_FAILURES and first > now()-FAIL_WINDOW


@accounts.post("/api/auth/signup")
@accounts.post("/api/auth/login")
@accounts.post("/api/auth/recover")
@database_route
def authenticate(db):
    operation = request.path.rsplit("/", 1)[1]
    data = (auth_fields("username", "password", "code") if operation == "recover"
            else auth_fields("username", "password"))
    name = field(data, "username").strip().lower()
    password = field(data, "password")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]{2,31}", name):
        return error("Use 3–32 letters, numbers or underscores. Start with a letter or number.")
    if operation != "login" and not valid_password(password):
        return error("Use a passphrase of 15–128 characters, including at least eight after trimming spaces.")
    if operation == "signup":
        uid, recovery = secrets.token_hex(16), secrets.token_urlsafe(24)
        added = db.run("""INSERT INTO cw_users(id,username,password_hash,recovery_hash,created_at)
                          VALUES (?,?,?,?,?) ON CONFLICT(username) DO NOTHING""",
                       (uid, name, HASHER.hash(password), digest(recovery), now()))
        if added.rowcount != 1:
            return error("Choose another username.", 409)
        return issue_session(db, uid, name, "account_created", recovery), 201

    if operation == "recover":
        code = field(data, "code").strip()
        # Independent of sign-in failures and IP. No account lookup affects this limit.
        if not consume(db, "recover:"+name, MAX_FAILURES, FAIL_WINDOW):
            return rejected(FAIL_WINDOW)
    user = db.one("""SELECT id,password_hash,recovery_hash,failures,first_failure
                     FROM cw_users WHERE username=?""", (name,), lock=True)
    if operation == "recover":
        good = secrets.compare_digest(digest(code), user[2] if user else "0"*64)
        if not user or not good:
            g.event = "recovery_failed"
            if user:
                audited(db, user[0], g.event)
            return error("Username or recovery code is incorrect.", 401)
        return replace_credentials(db, user[0], name, password, "account_recovered")

    allowed = user and not throttled(user[3], user[4])
    if not password_matches(user[1] if allowed else DUMMY, password) or not allowed:
        g.event = "login_failed"
        if allowed:
            failed(db, user[0], user[3], user[4], g.event)
        return error("Unable to sign in. Check your credentials or retry after 15 minutes.", 401)
    db.run("UPDATE cw_users SET failures=0, first_failure=0 WHERE id=?", (user[0],))
    return issue_session(db, user[0], name, "signed_in")


def replace_credentials(db, uid, name, password, event):
    code = secrets.token_urlsafe(24)
    db.run("""UPDATE cw_users SET password_hash=?,recovery_hash=?,failures=0,first_failure=0
              WHERE id=?""", (HASHER.hash(password), digest(code), uid))
    db.run("DELETE FROM cw_sessions WHERE user_id=?", (uid,))
    return issue_session(db, uid, name, event, code)


@accounts.get("/api/auth/session")
def session_info():
    if not session_hash():
        return jsonify(username=None)

    @private
    def identity(db):
        return jsonify(username=g.username, csrf=g.csrf, expires=g.expires)
    return identity()


@accounts.post("/api/auth/logout")
@accounts.post("/api/auth/revoke")
@private
def logout(db):
    auth_fields()
    if request.path.endswith("/revoke"):
        db.run("DELETE FROM cw_sessions WHERE user_id=? AND token_hash<>?", (g.user_id, g.token))
        audited(db, g.user_id, "other_sessions_ended")
        return jsonify(ok=True)
    db.run("DELETE FROM cw_sessions WHERE user_id=? AND token_hash=?", (g.user_id, g.token))
    audited(db, g.user_id, "signed_out")
    return clear_cookie(jsonify(ok=True))


@accounts.post("/api/auth/password")
@accounts.post("/api/auth/delete")
@private
def manage(db):
    data = auth_fields("current", "confirm" if request.path.endswith("/delete") else "password")
    stored, failures, first = db.one("SELECT password_hash,failures,first_failure FROM cw_users WHERE id=?",
                                     (g.user_id,), lock=True)
    if throttled(failures, first):
        return error("Wait 15 minutes or use your recovery code.", 429)
    if not password_matches(stored, field(data, "current")):
        failed(db, g.user_id, failures, first, "password_check_failed")
        return error("Current password is incorrect.", 400)
    if request.path.endswith("/delete"):
        if data.get("confirm") != g.username:
            return error("Type your username to confirm deletion.")
        db.run("DELETE FROM cw_users WHERE id=?", (g.user_id,))
        g.event = "account_deleted"
        return clear_cookie(jsonify(ok=True))
    password = field(data, "password")
    if not valid_password(password) or password == field(data, "current"):
        return error("Choose a different passphrase of 15–128 characters.")
    return replace_credentials(db, g.user_id, g.username, password, "password_changed")


@accounts.get("/api/account")
@private
def account(db):
    count = db.one("SELECT count(*) FROM cw_sessions WHERE user_id=? AND expires>? AND last_used>?",
                   (g.user_id, now(), now()-IDLE))[0]
    events = db.run("SELECT action,occurred FROM cw_audit WHERE user_id=? ORDER BY occurred DESC LIMIT 15",
                    (g.user_id,)).fetchall()
    saved = db.one("SELECT count(*) FROM cw_reports WHERE user_id=?", (g.user_id,))[0]
    return jsonify(username=g.username, sessions=count, reports=saved, events=events, expires=g.expires)


@accounts.route("/api/reports", methods=["GET", "POST"])
@private
def reports(db):
    if request.method == "POST" and request.args:
        return error("Saving a summary does not accept query parameters.")
    if set(request.args)-{"offset"} or len(request.args.getlist("offset")) > 1:
        return error("Invalid report page.")
    page = request.args.get("offset", "0")
    if not re.fullmatch(r"[0-9]{1,7}", page) or int(page) > 1000000:
        return error("Invalid report page.")
    offset = int(page)
    uid = g.user_id
    if request.method == "POST":
        summary = current_app.config["CALCULATE"](read_json())["summary"]
        values = [summary[k] for k in COLUMNS.split(",")[3:]]
        db.run(f"INSERT INTO cw_reports(user_id,{COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?)",
               (uid, secrets.token_hex(16), datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                current_app.config["MODEL_VERSION"], *values))
        audited(db, uid, "report_saved")
    rows = db.run(f"""SELECT {COLUMNS} FROM cw_reports WHERE user_id=?
                      ORDER BY created_at DESC,id DESC LIMIT 51 OFFSET ?""", (uid, offset)).fetchall()
    return jsonify(reports=[dict(zip(COLUMNS.split(","), row)) for row in rows[:50]], more=len(rows)>50)


@accounts.delete("/api/reports/<report_id>")
@private
def delete_report(db, report_id):
    auth_fields()
    if not re.fullmatch(r"[0-9a-f]{32}", report_id):
        return error("Report unavailable.", 404)
    result = db.run("DELETE FROM cw_reports WHERE user_id=? AND id=?", (g.user_id, report_id))
    if not result.rowcount:
        return error("Report unavailable.", 404)
    audited(db, g.user_id, "report_removed")
    return jsonify(ok=True)
