"""Small ASGI request-size guard for the local JSON API."""
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 8 * 1024
LIMIT_DETAIL = f"Request body exceeds {MAX_BODY_BYTES} bytes"


class PostBodyLimit:
    """Buffer bounded POST bodies before parsing and replay them to the app.

    Content-Length allows an early rejection, but actual ASGI bytes are counted
    even if the header is absent or understates the size. HTTP framing belongs
    to the server. This guard does not control server-level buffering or timeouts.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        async def reject() -> None:
            await JSONResponse({"detail": LIMIT_DETAIL}, status_code=413)(
                scope, receive, send)

        # Compare digit strings rather than converting arbitrary-size integers.
        # An invalid framing header is the HTTP server's responsibility.
        limit = str(MAX_BODY_BYTES).encode("ascii")
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length" and value.isdigit():
                declared = value.lstrip(b"0") or b"0"
                if (len(declared) > len(limit)
                        or (len(declared) == len(limit) and declared > limit)):
                    await reject()
                    return

        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                # No partial request is passed to JSON parsing or inference.
                return
            if event["type"] != "http.request":
                raise RuntimeError("Unexpected ASGI HTTP event")
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                await reject()
                return
            body.extend(chunk)
            if not event.get("more_body", False):
                break

        # Replay exactly one complete, bounded request; later calls can still
        # observe a disconnect through the original receive channel.
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
