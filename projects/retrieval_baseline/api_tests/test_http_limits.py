"""Exercise ASGI framing without relying on an HTTP client's chunk coalescing."""
from collections import deque
import json
import unittest

from http_limits import LIMIT_DETAIL, MAX_BODY_BYTES, PostBodyLimit


def request(body=b"", more_body=False):
    return {"type": "http.request", "body": body, "more_body": more_body}


class BodyLimitTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, events, headers=(), method="POST", scope_type="http"):
        incoming = deque(events)
        received = []
        sent = []
        app_calls = []

        async def receive():
            event = incoming.popleft()
            received.append(event)
            return event

        async def send(event):
            sent.append(event)

        async def application(scope, recv, _send):
            app_calls.append(scope)
            app_calls.append(await recv())
            if incoming:
                app_calls.append(await recv())

        await PostBodyLimit(application)(
            {"type": scope_type, "method": method, "headers": list(headers)},
            receive, send,
        )
        return received, sent, app_calls

    def assert_rejected(self, sent, app_calls):
        self.assertEqual(app_calls, [])
        self.assertEqual(sent[0]["type"], "http.response.start")
        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(json.loads(sent[1]["body"]), {"detail": LIMIT_DETAIL})

    async def test_chunked_exact_limit_replayed_once_then_disconnect(self):
        body = b"x" * MAX_BODY_BYTES
        disconnect = {"type": "http.disconnect"}
        received, sent, calls = await self.invoke([
            request(body[:3000], True), request(body[3000:]), disconnect,
        ])
        self.assertEqual(len(received), 3)
        self.assertEqual(sent, [])
        self.assertEqual(calls[1:], [request(body), disconnect])

    async def test_chunked_over_limit_rejected_without_consuming_remainder(self):
        received, sent, calls = await self.invoke([
            request(b"x" * MAX_BODY_BYTES, True), request(b"y", True),
            request(b"not consumed"),
        ])
        self.assertEqual(len(received), 2)
        self.assert_rejected(sent, calls)

    async def test_declared_over_limit_rejected_before_receive(self):
        for value in (b"8193", b"00008193", b"9" * 5000):
            with self.subTest(length=len(value)):
                received, sent, calls = await self.invoke(
                    [], headers=[(b"content-length", value)])
                self.assertEqual(received, [])
                self.assert_rejected(sent, calls)

    async def test_understated_length_cannot_bypass_byte_count(self):
        received, sent, calls = await self.invoke(
            [request(b"x" * (MAX_BODY_BYTES + 1))],
            headers=[(b"content-length", b"1")])
        self.assertEqual(len(received), 1)
        self.assert_rejected(sent, calls)

    async def test_disconnect_before_end_does_not_call_application(self):
        received, sent, calls = await self.invoke([
            request(b"partial", True), {"type": "http.disconnect"},
        ])
        self.assertEqual(len(received), 2)
        self.assertEqual(sent, [])
        self.assertEqual(calls, [])

    async def test_empty_and_declared_exact_limit(self):
        for body in (b"", b"x" * MAX_BODY_BYTES):
            with self.subTest(size=len(body)):
                received, sent, calls = await self.invoke(
                    [request(body)], headers=[(b"content-length", str(len(body)).encode())])
                self.assertEqual(len(received), 1)
                self.assertEqual(sent, [])
                self.assertEqual(calls[1], request(body))

    async def test_non_post_and_non_http_scopes_pass_through(self):
        for method, scope_type, event in (
            ("GET", "http", request(b"x" * (MAX_BODY_BYTES + 1))),
            ("POST", "lifespan", {"type": "lifespan.startup"}),
        ):
            with self.subTest(method=method, scope_type=scope_type):
                received, sent, calls = await self.invoke(
                    [event], method=method, scope_type=scope_type)
                self.assertEqual(received, [event])
                self.assertEqual(calls[1], event)
                self.assertEqual(sent, [])


if __name__ == "__main__":
    unittest.main()
