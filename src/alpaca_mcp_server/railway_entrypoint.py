"""
Railway cloud entrypoint with bearer token authentication.

Wraps the Alpaca MCP server's streamable-http transport with a
bearer-token gate so only callers that know the secret can use it.
"""

import asyncio
import os
import sys

import uvicorn
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class BearerAuthMiddleware:
    """ASGI middleware that rejects requests lacking a valid Bearer token."""

    def __init__(self, app: ASGIApp, token: str):
        self.app = app
        self.token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")

        if path == "/health":
            resp = PlainTextResponse("ok")
            await resp(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        auth_value = headers.get(b"authorization", b"").decode()

        if auth_value != f"Bearer {self.token}":
            resp = JSONResponse(
                {"error": "Unauthorized", "hint": "Provide Authorization: Bearer <token>"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await resp(scope, receive, send)
            return

        await self.app(scope, receive, send)


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    allowed_hosts_raw = os.environ.get("ALLOWED_HOSTS", "")
    auth_token = os.environ.get("MCP_AUTH_TOKEN", "")

    from alpaca_mcp_server.server import mcp  # noqa: E402  (side-effects on import)

    mcp.settings.host = host
    mcp.settings.port = port

    if allowed_hosts_raw:
        from mcp.server.transport_security import TransportSecuritySettings

        hosts_list = [h.strip() for h in allowed_hosts_raw.split(",") if h.strip()]
        all_allowed: list[str] = []
        for h in hosts_list:
            if ":" not in h:
                all_allowed.append(h)
                all_allowed.append(f"{h}:*")
            else:
                all_allowed.append(h)
        all_allowed += [
            "127.0.0.1", "127.0.0.1:*",
            "localhost", "localhost:*",
            "[::1]", "[::1]:*",
        ]
        allowed_origins = (
            [f"https://{h}" for h in hosts_list]
            + [f"http://{h}" for h in hosts_list]
            + ["http://127.0.0.1:*", "http://localhost:*"]
        )
        mcp.settings.transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=all_allowed,
            allowed_origins=allowed_origins,
        )
        print(f"DNS rebinding protection: {', '.join(hosts_list)}", file=sys.stderr)

    app: ASGIApp = mcp.streamable_http_app()

    if auth_token:
        app = BearerAuthMiddleware(app, auth_token)
        print("Bearer-token authentication enabled", file=sys.stderr)
    else:
        print("WARNING: MCP_AUTH_TOKEN not set — server is unprotected!", file=sys.stderr)

    print(f"Starting on http://{host}:{port}", file=sys.stderr)

    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()
