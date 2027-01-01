"""Check the request boundary against a running loopback Uvicorn server.

No external endpoints are accepted. Start the API separately; see QA_API.md.
"""
import argparse
import http.client
import json

LIMIT = 8192  # Public contract, independently checked over HTTP.


def request(port, path, body=None, *, chunked=False):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if chunked:
        # Ensure HTTP/1.1 chunked framing with multiple separately sent chunks.
        headers["Transfer-Encoding"] = "chunked"
        raw = body
        body = (raw[i:i + 1024] for i in range(0, len(raw), 1024))
    try:
        connection.request("GET" if body is None else "POST", path, body=body,
                           headers=headers, encode_chunked=chunked)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def run(port):
    path = "/v1/answer"
    example = b'{"question":"renew borrowed books"}'
    exact = example + b" " * (LIMIT - len(example))

    health, data = request(port, "/healthz")
    assert health == 200 and data["status"] == "ok"
    print("health: 200")

    for chunked in (False, True):
        framing = "chunked" if chunked else "Content-Length"
        status, data = request(port, path, exact, chunked=chunked)
        assert status == 200 and data["status"] == "evidence_found", (status, data)
        print(f"{framing}: {LIMIT} bytes -> 200")
        status, data = request(port, path, exact + b" ", chunked=chunked)
        assert status == 413 and data == {"detail": f"Request body exceeds {LIMIT} bytes"}
        print(f"{framing}: {LIMIT + 1} bytes -> 413")

    marker = "synthetic-rejected-input-marker"
    status, data = request(port, path, json.dumps({"question": [marker]}).encode())
    assert status == 422 and data == {"detail": "Invalid request body"}
    print("invalid input: 422 without reflected input")

    status, data = request(port, path, example)
    assert status == 200 and data["status"] == "evidence_found"
    print("subsequent valid request: 200")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    run(parser.parse_args().port)
