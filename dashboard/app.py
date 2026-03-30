#!/usr/bin/env python3
import json
import os
import sqlite3
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "study_planner.db"
HTML_NAME = "study_planner.html"
HOST = "127.0.0.1"
PORT = int(os.environ.get("STUDY_DASHBOARD_PORT", "5500"))


def ensure_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def read_state() -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT data, updated_at FROM app_state WHERE id = 1").fetchone()
    if not row:
        return None
    data, updated_at = row
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        return None
    return {"state": parsed, "updated_at": updated_at}


def write_state(state: dict) -> str:
    updated_at = datetime.now().isoformat(timespec="seconds")
    encoded = json.dumps(state, ensure_ascii=False)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO app_state (id, data, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              data = excluded.data,
              updated_at = excluded.updated_at
            """,
            (encoded, updated_at),
        )
        conn.commit()
    return updated_at


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.path = f"/{HTML_NAME}"
            return super().do_GET()

        if parsed.path == "/api/state":
            payload = read_state()
            if payload is None:
                payload = {"state": None, "updated_at": None}
            return self._send_json(200, payload)

        if parsed.path == "/api/health":
            return self._send_json(200, {"ok": True, "db": str(DB_PATH), "port": PORT})

        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/state":
            return self._send_json(404, {"error": "not found"})

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_len = 0

        raw = self.rfile.read(content_len) if content_len > 0 else b""
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            return self._send_json(400, {"error": "invalid json"})

        state = body.get("state")
        if not isinstance(state, dict):
            return self._send_json(400, {"error": "state must be an object"})

        updated_at = write_state(state)
        return self._send_json(200, {"ok": True, "updated_at": updated_at})

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _send_json(self, status: int, payload: dict):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    ensure_db()
    try:
        server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    except OSError as exc:
        print(f"Failed to bind {HOST}:{PORT}: {exc}")
        print("Tip: stop the service that is already using this port, then retry.")
        raise SystemExit(1)

    print(f"Dashboard server: http://{HOST}:{PORT}")
    print(f"SQLite DB: {DB_PATH}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

