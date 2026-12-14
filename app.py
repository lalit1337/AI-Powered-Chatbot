"""
app.py
------
Flask web server for the ShopEase support chatbot.

Run locally:   python app.py        ->  http://127.0.0.1:5000
Admin logs:    http://127.0.0.1:5000/admin   (default login: admin / admin123)
"""

import csv
import hmac
import io
import os
import uuid
from functools import wraps

from flask import Flask, Response, jsonify, render_template, request, session

from database import get_logs, get_stats, init_db, log_chat
from nlp_engine import ChatbotEngine

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-key")

# Change these (via environment variables) before deploying!
ADMIN_USER = os.environ.get("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")

MAX_MESSAGE_LENGTH = 500

init_db()
engine = ChatbotEngine()


# ---------------------------------------------------------------------------
# Simple HTTP Basic Auth for the admin pages
# ---------------------------------------------------------------------------
def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        auth = request.authorization
        valid = (
            auth is not None
            and hmac.compare_digest(auth.username or "", ADMIN_USER)
            and hmac.compare_digest(auth.password or "", ADMIN_PASSWORD)
        )
        if not valid:
            return Response(
                "Admin login required.",
                401,
                {"WWW-Authenticate": 'Basic realm="Chatbot Admin"'},
            )
        return view(*args, **kwargs)

    return wrapped


# ---------------------------------------------------------------------------
# Public routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()

    if not message:
        return jsonify({"error": "Please type a message."}), 400
    message = message[:MAX_MESSAGE_LENGTH]

    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())

    result = engine.predict(message, last_intent=session.get("last_intent"))

    # Remember the topic so follow-up questions work ("how long does that take?")
    if result["intent"] != "fallback":
        session["last_intent"] = result["intent"]

    log_chat(
        session["session_id"],
        message,
        result["response"],
        result["intent"],
        result["confidence"],
    )

    return jsonify(
        {
            "reply": result["response"],
            "intent": result["intent"],
            "confidence": result["confidence"],
        }
    )


@app.route("/reset", methods=["POST"])
def reset():
    """Start a fresh conversation (clears the remembered context)."""
    session.pop("last_intent", None)
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Admin routes
# ---------------------------------------------------------------------------
@app.route("/admin")
@admin_required
def admin():
    return render_template(
        "admin.html",
        logs=get_logs(200),
        stats=get_stats(),
        method=engine.method,
    )


@app.route("/admin/export.csv")
@admin_required
def export_csv():
    logs = get_logs(100000)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["id", "session_id", "timestamp", "user_message", "bot_reply", "intent", "confidence"]
    )
    for row in logs:
        writer.writerow(
            [
                row["id"],
                row["session_id"],
                row["timestamp"],
                row["user_message"],
                row["bot_reply"],
                row["intent"],
                row["confidence"],
            ]
        )
    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=chat_logs.csv"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
