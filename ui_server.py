import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from ui_backend import ShiftGuardBackend, assess_acute_symptoms

ROOT = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(ROOT, "ui")
BACKEND = ShiftGuardBackend()


class ShiftGuardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, data, status=200):
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path):
        rel_path = rel_path.lstrip("/") or "index.html"
        safe_path = os.path.normpath(os.path.join(UI_DIR, rel_path))
        if not safe_path.startswith(os.path.abspath(UI_DIR)) or not os.path.isfile(safe_path):
            self._send_json({"error": "Not found"}, status=404)
            return
        ctype, _ = mimetypes.guess_type(safe_path)
        with open(safe_path, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        try:
            if path == "/api/bootstrap":
                self._send_json(BACKEND.get_bootstrap_payload())
                return
            if path == "/api/robustness/jobs":
                self._send_json({"jobs": BACKEND.get_robustness_jobs()})
                return
            if path == "/api/datasets/inspect":
                key = qs.get("key", ["uci_all"])[0]
                self._send_json(BACKEND.inspect_dataset(key))
                return
            if path.startswith("/api/doc/"):
                fname = os.path.basename(path[len("/api/doc/"):])
                if fname not in BACKEND.docs:
                    self._send_json({"error": "Document not found"}, status=404)
                    return
                self._send_json({"name": fname, "text": BACKEND.docs[fname]})
                return
            self._serve_static(path)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        try:
            payload = self._read_json()
            if path == "/api/predict":
                self._send_json(BACKEND.predict(payload))
                return
            if path == "/api/robustness/start":
                self._send_json(BACKEND.start_robustness_job(payload))
                return
            if path == "/api/uncertainty/evaluate":
                self._send_json(BACKEND.evaluate_uncertainty(payload))
                return
            if path == "/api/datasets/upload":
                self._send_json(BACKEND.upload_dataset(payload))
                return
            if path == "/api/models/train":
                self._send_json(BACKEND.train_model_action(payload))
                return
            if path == "/api/models/tune":
                self._send_json(BACKEND.tune_model_action(payload))
                return
            if path == "/api/cardiac/acute-assess":
                res = assess_acute_symptoms(payload)
                BACKEND._log_activity("safety", f"Acute symptom safety check: {res['triage_level']}.")
                self._send_json(res)
                return
            if path == "/api/history/clear":
                BACKEND.storage.clear_history()
                BACKEND.prediction_history = []
                BACKEND.robustness_jobs = {}
                BACKEND.robustness_order = []
                BACKEND._log_activity("system", "Cleared persisted prediction and experiment history.")
                self._send_json({"ok": True})
                return
            if path == "/api/rag":
                self._send_json(BACKEND.rag_chat(payload))
                return
            if path == "/api/settings":
                for k in ("active_model", "active_dataset", "train_scope", "rag_backend"):
                    if k in payload:
                        BACKEND.settings[k] = None if payload[k] in (None, "") else str(payload[k])
                if "threshold" in payload:
                    BACKEND.settings["threshold"] = float(payload["threshold"])
                if "rag_top_k" in payload:
                    BACKEND.settings["rag_top_k"] = int(payload["rag_top_k"])
                BACKEND.storage.save_settings(BACKEND.settings)
                BACKEND._log_activity(
                    "settings",
                    f"Updated active_model={BACKEND.settings['active_model'] or 'None'}, active_dataset={BACKEND.settings['active_dataset'] or 'None'}.",
                )
                self._send_json({"settings": BACKEND.settings})
                return
            self._send_json({"error": "Unknown endpoint"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def main():
    host = os.getenv("SHIFTGUARD_HOST", "127.0.0.1")
    port = int(os.getenv("SHIFTGUARD_PORT", "8000"))
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, port), ShiftGuardHandler)
    print(f"ShiftGuard application server running at http://{host}:{port}")
    print("Research & educational prototype only. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ShiftGuard server...")
        server.server_close()


if __name__ == "__main__":
    main()
