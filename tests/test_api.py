"""HTTP regression tests for a freshly compiled VectorEngine server.
Uses a simulated Ollama service; does not download models or make external calls.
"""
import json
import os
import pathlib
import random
import socket
import subprocess
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = pathlib.Path(os.environ.get("VECTOR_TEST_EXE", str(ROOT / ("db.exe" if os.name == "nt" else "db")))).resolve()


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class MockOllama(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self.respond(200, {"models": []}) if self.path == "/api/tags" else self.respond(404, {})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            text = data["input"]
            if "FAIL_EMBED" in text:
                return self.respond(500, {"error": "mock failure"})
            if "OTHER_DIM" in text:
                return self.respond(200, {"embeddings": [[1, 0]]})
            if "IRRELEVANT" in text:
                return self.respond(200, {"embeddings": [[-1, 0, 0]]})
            return self.respond(200, {"embeddings": [[1, 0, 0]]})
        if self.path == "/api/generate":
            if "FAIL_GENERATION" in data["prompt"]:
                return self.respond(500, {"error": "mock generation failure"})
            assert "Excerpts:" in data["prompt"]
            assert "only from" in data["prompt"]
            return self.respond(200, {"response": "Mock grounded answer [1]."})
        self.respond(404, {})


class Server:
    def __init__(self, ollama_port):
        self.port = free_port()
        env = dict(os.environ, VECTOR_PORT=str(self.port), OLLAMA_PORT=str(ollama_port))
        self.process = subprocess.Popen(
            [str(EXE)], cwd=ROOT, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(100):
            if self.process.poll() is not None:
                self.close()
                raise RuntimeError("Server terminated before startup")
            try:
                if self.call("/health")[0] == 200:
                    return
            except OSError:
                time.sleep(.05)
        self.close()
        raise RuntimeError("Server startup timed out")

    def call(self, path, method="GET", body=None, headers=None):
        h = dict(headers or {})
        if body is not None:
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            h.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=body, method=method, headers=h)
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            raw = response.read().decode()
            data = json.loads(raw) if "application/json" in response.headers.get("Content-Type", "") else raw
            return response.status, data

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)

    def search(self, q, algo="bruteforce", metric="cosine", k=5):
        return self.call("/search?" + urllib.parse.urlencode({
            "v": ",".join(map(str, q)), "algo": algo, "metric": metric, "k": k,
        }))


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Server(free_port())

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def test_home_and_offline(self):
        status, home = self.s.call("/")
        self.assertEqual(status, 200)
        self.assertIn("<h1>RohitAI</h1>", home)
        self.assertIn("<title>RohitAI VectorEngine", home)
        status, info = self.s.call("/status")
        self.assertFalse(info["ollamaAvailable"])
        self.assertEqual(info["demoCount"], 20)

    def test_all_algorithms_metrics(self):
        q = [0.9]*4+[0.1]*12
        for metric in ("cosine", "euclidean", "manhattan"):
            for algo in ("hnsw", "kdtree", "bruteforce"):
                status, data = self.s.search(q, algo, metric)
                self.assertEqual(status, 200)
                self.assertEqual(len(data["results"]), 5)
                self.assertEqual(data["results"][0]["category"], "cs")
                self.assertEqual(data["metric"], metric)
                self.assertEqual(data["algo"], algo)

    def test_bad_search_inputs(self):
        for k in (0, -1, 101, "3x"):
            self.assertEqual(self.s.search([.1]*16, k=k)[0], 400)
        for q in ([.1]*15, ["NaN"]*16, ["1e1000"]*16, ["bad"]*16):
            self.assertEqual(self.s.search(q)[0], 400)
        self.assertEqual(self.s.search([.1]*16, algo="bad")[0], 400)
        self.assertEqual(self.s.search([.1]*16, metric="bad")[0], 400)

    def test_insert_delete_and_unicode(self):
        msg = 'नमस्ते 😀 \\ " quote\n\t\b <img src=x>'
        status, data = self.s.call("/insert", "POST", {"metadata": msg, "category": "test", "embedding": [.22]*16})
        self.assertEqual(status, 200)
        id = data["id"]
        self.assertTrue(any(x["id"] == id and x["metadata"] == msg for x in self.s.call("/items")[1]))
        self.assertEqual(self.s.call(f"/delete/{id}", "DELETE")[0], 200)
        self.assertEqual(self.s.call(f"/delete/{id}", "DELETE")[0], 404)

    def test_json_validation(self):
        for body in (b'{"metadata":"x","category":"y","embedding":[1,2,]}', b'{"metadata": "x",}', b'{"metadata":"x","metadata":"y"}'):
            self.assertEqual(self.s.call("/insert", "POST", body)[0], 400)
        self.assertEqual(self.s.call("/insert", "POST", {"metadata":"x","category":"y","embedding":[0]*15})[0],400)
        self.assertEqual(self.s.call("/insert","POST",b'{}',{"Content-Type":"text/plain"})[0],415)

    def test_benchmark_and_graph(self):
        url = "/benchmark?" + urllib.parse.urlencode({"v":",".join([".1"]*16),"metric":"cosine","k":5})
        # JSON numbers require leading zero.
        url = url.replace(".1", "0.1")
        status, data = self.s.call(url)
        self.assertEqual(status, 200)
        self.assertTrue(all(k in data for k in ("hnswUs","kdtreeUs","bruteforceUs")))
        status, graph = self.s.call("/hnsw-info")
        self.assertEqual(status, 200)
        self.assertEqual(graph["nodesPerLayer"][0], graph["nodeCount"])

    def test_offline_rag_failure(self):
        self.assertEqual(self.s.call("/doc/insert","POST",{"title":"Topic","text":"Text"})[0],503)
        self.assertEqual(self.s.call("/doc/ask","POST",{"question":"Topic","k":3})[0],409)

    def test_cross_origin_rejected(self):
        self.assertEqual(self.s.call("/items",headers={"Origin":"https://untrusted.example"})[0],403)


class SearchMutationTests(unittest.TestCase):
    def test_kdtree_exact_and_hnsw_after_deletion(self):
        s=Server(free_port())
        try:
            r=random.Random(42)
            # Include negative/large coordinates and differently scaled vectors.
            for i in range(75):
                vector=[r.uniform(-10,10) for _ in range(16)]
                status, _ = s.call("/insert","POST",{"metadata":f"test {i}","category":"test","embedding":vector})
                self.assertEqual(status,200)
            for _ in range(12):
                q=[r.uniform(-10,10) for _ in range(16)]
                for metric in ("cosine","euclidean","manhattan"):
                    bf=s.search(q,"bruteforce",metric,10)[1]["results"]
                    kd=s.search(q,"kdtree",metric,10)[1]["results"]
                    self.assertEqual([v["id"] for v in kd],[v["id"] for v in bf])
            for item in s.call("/items")[1]:
                self.assertEqual(s.call(f"/delete/{item['id']}","DELETE")[0],200)
            self.assertEqual(s.search([1]*16,"hnsw")[1]["results"],[])
            self.assertEqual(s.call("/hnsw-info")[1]["topLayer"],-1)
            s.call("/insert","POST",{"metadata":"new","category":"test","embedding":[1]*16})
            self.assertEqual(len(s.search([1]*16,"hnsw")[1]["results"]),1)
        finally:
            s.close()


class RAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock=ThreadingHTTPServer(("127.0.0.1",0),MockOllama)
        cls.thread=threading.Thread(target=cls.mock.serve_forever,daemon=True)
        cls.thread.start()
        cls.s=Server(cls.mock.server_address[1])

    @classmethod
    def tearDownClass(cls):
        cls.s.close()
        cls.mock.shutdown()
        cls.mock.server_close()

    def test_rag_lifecycle(self):
        status, info=self.s.call("/status")
        self.assertTrue(info["ollamaAvailable"])
        status,data=self.s.call("/doc/insert","POST",{"title":"Test","text":"A test document about AI."})
        self.assertEqual(status,200)
        self.assertEqual(data["dims"],3)
        id=data["ids"][0]
        self.assertEqual(len(self.s.call("/doc/search","POST",{"question":"AI"})[1]["contexts"]),1)
        status,data=self.s.call("/doc/ask","POST",{"question":"AI"})
        self.assertEqual(status,200)
        self.assertEqual(data["answer"],"Mock grounded answer [1].")
        self.assertEqual(len(data["contexts"]),1)
        status,data=self.s.call("/doc/ask","POST",{"question":"IRRELEVANT"})
        self.assertEqual(status,200)
        self.assertEqual(data["contexts"],[])
        self.assertIn("No sufficiently relevant",data["answer"])
        self.assertEqual(self.s.call("/doc/ask","POST",{"question":"FAIL_GENERATION"})[0],503)
        self.assertEqual(self.s.call("/doc/ask","POST",{"question":"OTHER_DIM"})[0],400)
        self.assertEqual(self.s.call("/doc/insert","POST",{"title":"Test","text":"OTHER_DIM"})[0],400)
        self.assertEqual(len(self.s.call("/doc/list")[1]),1)
        self.assertEqual(self.s.call(f"/doc/delete/{id}","DELETE")[0],200)
        self.assertEqual(self.s.call("/status")[1]["docDims"],0)

    def test_batch_is_not_partially_inserted(self):
        before=len(self.s.call("/doc/list")[1])
        text="word "*260+"FAIL_EMBED"
        self.assertEqual(self.s.call("/doc/insert","POST",{"title":"Batch","text":text})[0],503)
        self.assertEqual(len(self.s.call("/doc/list")[1]),before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
