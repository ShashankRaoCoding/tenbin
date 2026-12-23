import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import pytest

from tenbin.server import make_server


@pytest.fixture(scope="module")
def url(stance):
    server = make_server(stance, port=0)  # 0: any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def post(url, body, **headers):
    headers = {"Content-Type": "application/json"} | headers
    req = urllib.request.Request(url + "/api/judge", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req) as res:
            return res.status, json.load(res)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_info(url):
    with urllib.request.urlopen(url + "/api/info") as res:
        assert json.load(res)["name"] == "tenbin"


def test_judge(url):
    status, got = post(url, {"pairs": [["yes", "a"], ["no", "a"]]})
    assert status == 200
    assert [v["answer"] for v in got["verdicts"]] == ["supports", "contradicts"]


@pytest.mark.parametrize("body", [
    {}, [], {"pairs": "yes"}, {"pairs": [["one"]]}, {"pairs": [["a", 1]]}, {"pairs": [["a", "b"]] * 65},
])
def test_bad_requests_are_explained(url, body):
    status, got = post(url, body)
    assert status == 400 and got["error"]


def test_web_pages_are_refused(url):
    ok = {"pairs": [["a", "b"]]}
    assert post(url, ok, **{"Content-Type": "text/plain"})[0] == 415
    assert post(url, ok, Host="evil.example")[0] == 403


def test_child_stops_with_its_parent(model_folder):
    p = subprocess.Popen(
        [sys.executable, "-c", "from tenbin.cli import main; main()",
         "--serve", "--child", "--port", "0", "--model", str(model_folder)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    assert p.stdout.readline().startswith("tenbin: ready http://127.0.0.1:")
    p.stdin.close()
    assert p.wait(timeout=10) == 0
