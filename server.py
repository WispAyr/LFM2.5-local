#!/usr/bin/env python3
"""
LFM2.5 Web Server — serves the chat UI + proxies /v1/* to MLX-LM server.
Uses ThreadingHTTPServer and http.client for proper SSE streaming.

Quick start:
    Terminal 1:  python3 -m mlx_lm.server --model LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit --port 8080
    Terminal 2:  python3 server.py
    Browser:     http://localhost:3000
"""

import http.server
import http.client
import socketserver
import os
import json
import signal
import threading

STATIC_DIR = os.path.dirname(os.path.abspath(__file__))
MLX_HOST = "127.0.0.1"
MLX_PORT = 8080
PORT = 3000


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ProxyHandler(http.server.SimpleHTTPRequestHandler):
    """Serves static files + forwards /v1/* to MLX-LM server with true streaming."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    def do_GET(self):
        if self.path.startswith("/v1/"):
            self._proxy("GET")
        else:
            super().do_GET()

    def do_POST(self):
        if self.path.startswith("/v1/"):
            self._proxy("POST")
        else:
            self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _proxy(self, method):
        body = None
        if method == "POST":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""

        # Determine if streaming
        is_sse = False
        if body:
            try:
                is_sse = json.loads(body).get("stream", False)
            except Exception:
                pass

        try:
            conn = http.client.HTTPConnection(MLX_HOST, MLX_PORT, timeout=120)
            headers = {"Content-Type": "application/json"}
            conn.request(method, self.path, body=body, headers=headers)
            resp = conn.getresponse()

            self.send_response(resp.status)
            self._cors()

            if is_sse and resp.status == 200:
                # Stream SSE chunks directly to browser
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                while True:
                    chunk = resp.read(256)
                    if not chunk:
                        break
                    # Send as HTTP chunked encoding
                    self.wfile.write(f"{len(chunk):x}\r\n".encode())
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()

                # End chunk
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                # Non-streaming: read all and forward
                data = resp.read()
                for key in ("Content-Type",):
                    val = resp.getheader(key)
                    if val:
                        self.send_header(key, val)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            conn.close()

        except (ConnectionRefusedError, ConnectionResetError, OSError) as e:
            self.send_response(502)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"MLX server unavailable: {e}"}).encode())

        except BrokenPipeError:
            pass  # Client disconnected

    def log_message(self, fmt, *args):
        msg = fmt % args
        tag = "🔀 API   " if "/v1/" in msg else "📄 STATIC"
        print(f"  {tag} {msg}")


if __name__ == "__main__":
    print("=" * 60)
    print("  LFM2.5 Chat · http://localhost:3000")
    print("=" * 60)
    print(f"  Static: {STATIC_DIR}")
    print(f"  Proxy:  http://{MLX_HOST}:{MLX_PORT}/v1/*")
    print(f"\n  ⚡ MLX server must be running on port {MLX_PORT}")
    print()

    server = ThreadingHTTPServer(("0.0.0.0", PORT), ProxyHandler)

    def _shutdown(signum, frame):
        print(f"\n🛑 Received signal {signum}, shutting down...")
        server.shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.serve_forever()
    finally:
        print("Stopped.")
        server.server_close()
