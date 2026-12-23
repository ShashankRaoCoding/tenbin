"""A small local server, so another program can ask for verdicts.

    GET  /api/info   {"name": "tenbin", "version": "0.1.0", "protocol": 1}
    POST /api/judge  {"pairs": [["paper's sentence", "your sentence"], ...]}
                     {"verdicts": [{"answer": "supports", "scores": {...}}, ...]}
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tenbin import __version__

PORT = 8651
PROTOCOL = 1            # goes up when the messages above change
MAX_BYTES = 1_000_000   # of a request
MAX_PAIRS = 64          # per request


class BadRequest(Exception):
    pass


def read_pairs(body):
    """The pairs in a request's JSON, or BadRequest saying what is wrong."""
    try:
        pairs = json.loads(body)["pairs"]
    except (ValueError, KeyError, TypeError):
        raise BadRequest('send JSON like {"pairs": [["paper", "yours"]]}') from None
    if not isinstance(pairs, list) or len(pairs) > MAX_PAIRS:
        raise BadRequest(f"pairs must be a list of at most {MAX_PAIRS}")
    for p in pairs:
        if not (isinstance(p, list) and len(p) == 2 and all(isinstance(s, str) for s in p)):
            raise BadRequest("each pair must be two sentences")
    return pairs


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.is_local():
            return
        if self.path != "/api/info":
            return self.reply(404, {"error": "not found"})
        self.reply(200, {"name": "tenbin", "version": __version__, "protocol": PROTOCOL})

    def do_POST(self):
        if not self.is_local():
            return
        if self.path != "/api/judge":
            return self.reply(404, {"error": "not found"})
        # A web page cannot send this type to us without asking first.
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "send application/json"})
        try:
            pairs = read_pairs(self.body())
        except BadRequest as e:
            return self.reply(400, {"error": str(e)})
        verdicts = self.server.stance.judge(pairs)
        self.reply(200, {"verdicts": [vars(v) for v in verdicts]})

    def body(self):
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MAX_BYTES:
            self.close_connection = True
            raise BadRequest("the request is too large or has no length")
        return self.rfile.read(int(length))

    def is_local(self):
        """Refuse requests a web page made by pointing its own name at us."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost"):
            return True
        self.reply(403, {"error": "local requests only"})
        return False

    def reply(self, status, answer):
        data = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass  # sentences are private, and a line per request is noise


def make_server(stance, port=PORT):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.stance = stance
    return server
