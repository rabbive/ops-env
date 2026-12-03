"""Optional shared-token authentication for the environment server.

When ``SUPPORTDESK_API_TOKEN`` is set, every HTTP and WebSocket request must
present that token, except ``GET /health``. Clients send it as
``Authorization: Bearer <token>``. Browsers opening the debug UI can visit
``/web/?access_token=<token>`` once; the server then sets an HttpOnly cookie
and redirects to the same page without the token in the URL.

When the variable is unset the server stays open, which is what the public
OpenEnv evaluation flow expects.
"""

from __future__ import annotations

import hmac
import json
import os
from http.cookies import SimpleCookie
from typing import Optional
from urllib.parse import parse_qsl, urlencode

from starlette.types import ASGIApp, Receive, Scope, Send

TOKEN_ENV_VAR = "SUPPORTDESK_API_TOKEN"
COOKIE_NAME = "supportdesk_token"
QUERY_PARAM = "access_token"
PUBLIC_PATHS = frozenset({"/health"})


def configured_token() -> Optional[str]:
    token = os.getenv(TOKEN_ENV_VAR, "").strip()
    return token or None


def _header(scope: Scope, name: bytes) -> Optional[str]:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def _presented_token(scope: Scope) -> Optional[str]:
    authorization = _header(scope, b"authorization")
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    cookie_header = _header(scope, b"cookie")
    if cookie_header:
        cookie: SimpleCookie = SimpleCookie()
        try:
            cookie.load(cookie_header)
        except Exception:
            return None
        morsel = cookie.get(COOKIE_NAME)
        if morsel is not None:
            return morsel.value
    return None


def _matches(presented: Optional[str], expected: str) -> bool:
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


class TokenAuthMiddleware:
    """ASGI middleware that enforces the shared token on HTTP and WebSocket."""

    def __init__(self, app: ASGIApp, token: Optional[str] = None) -> None:
        self.app = app
        self.token = token if token is not None else configured_token()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.token is None or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if scope["type"] == "http" and path in PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return

        if _matches(_presented_token(scope), self.token):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "http" and await self._exchange_query_token(scope, send):
            return

        if scope["type"] == "websocket":
            # Closing before accept makes the server reject the handshake.
            await send({"type": "websocket.close", "code": 1008})
            return

        body = json.dumps({"detail": "Missing or invalid API token."}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", b"Bearer"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def _exchange_query_token(self, scope: Scope, send: Send) -> bool:
        """Turn a valid ``?access_token=`` on a GET into a cookie and redirect."""

        if scope.get("method") != "GET":
            return False
        query = parse_qsl(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True)
        presented = next((value for key, value in query if key == QUERY_PARAM), None)
        if not _matches(presented, self.token or ""):
            return False
        remaining = urlencode([(key, value) for key, value in query if key != QUERY_PARAM])
        location = scope.get("root_path", "") + scope.get("path", "/")
        if remaining:
            location = f"{location}?{remaining}"
        secure = "; Secure" if scope.get("scheme") in ("https", "wss") else ""
        cookie = (
            f"{COOKIE_NAME}={self.token}; Path=/; HttpOnly; SameSite=Lax{secure}"
        ).encode("latin-1")
        await send(
            {
                "type": "http.response.start",
                "status": 303,
                "headers": [
                    (b"location", location.encode("latin-1")),
                    (b"set-cookie", cookie),
                    (b"cache-control", b"no-store"),
                    (b"content-length", b"0"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b""})
        return True
