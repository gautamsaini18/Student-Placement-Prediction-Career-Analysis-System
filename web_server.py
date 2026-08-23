"""
web_server.py
-------------
Lightweight, Zero-Dependency Local Web Server & Interactive Web UI.
Built strictly using Python Standard Library ('http.server', 'urllib', 'json').

Features:
- Responsive, Accessible (WCAG 2.1 AA) Glassmorphic Web Dashboard.
- Served at: http://localhost:8000 or http://127.0.0.1:8000
- RESTful JSON API Endpoints:
  - POST /api/predict  : Accepts student attributes, validates, returns prediction & recommendations JSON.
  - GET  /api/health   : Health check endpoint.
"""

import os
import sys
import json
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prediction.prediction_system import PlacementPredictor, FEATURE_RANGES

# Initialize Predictor Instance
try:
    PREDICTOR = PlacementPredictor()
except Exception:
    PREDICTOR = None


def get_html_content():
    """Reads index.html from project directory or falls back to template."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(base_dir, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<html><body><h1>Student Placement Dashboard</h1></body></html>"


class RequestHandler(BaseHTTPRequestHandler):
    """Custom HTTP Request Handler serving static HTML and REST JSON endpoints."""

    def _set_headers(self, status_code: int = 200, content_type: str = "application/json"):
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed_path = urllib.parse.urlparse(self.path).path
        if parsed_path == "/" or parsed_path == "/index.html":
            self._set_headers(200, "text/html; charset=utf-8")
            self.wfile.write(get_html_content().encode("utf-8"))
        elif parsed_path == "/api/health":
            self._set_headers(200)
            self.wfile.write(json.dumps({"status": "healthy"}).encode("utf-8"))
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))

    def do_POST(self):
        parsed_path = urllib.parse.urlparse(self.path).path
        if parsed_path == "/api/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            
            try:
                student_data = json.loads(post_data.decode("utf-8"))
            except Exception:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Invalid JSON body"}).encode("utf-8"))
                return

            if PREDICTOR is None:
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": "Predictor model not loaded. Run main.py first."}).encode("utf-8"))
                return

            try:
                result = PREDICTOR.predict(student_data)
                self._set_headers(200)
                self.wfile.write(json.dumps(result).encode("utf-8"))
            except ValueError as val_err:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": str(val_err)}).encode("utf-8"))
            except Exception as exc:
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": f"Inference failure: {str(exc)}"}).encode("utf-8"))
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))


def start_web_server(port: int = 8000):
    """Starts the lightweight local web server on specified port."""
    server_address = ("", port)
    httpd = HTTPServer(server_address, RequestHandler)
    url = f"http://127.0.0.1:{port}"
    print("==================================================")
    print("      STUDENT PLACEMENT PREDICTION WEB SERVER     ")
    print("==================================================")
    print(f"[+] Server running at: {url}")
    print(f"[+] Local Web Dashboard URL: http://localhost:{port}")
    print("==================================================\n")
    return httpd, url


if __name__ == "__main__":
    import webbrowser
    httpd, server_url = start_web_server(8000)
    webbrowser.open(server_url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Web server stopped cleanly.")
