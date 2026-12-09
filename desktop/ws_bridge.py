"""Serve the local game page and send prediction state to its browser."""
import asyncio
import json
import threading
import secrets
from concurrent.futures import Future
from http import HTTPStatus

from websockets.asyncio.server import broadcast, serve
from websockets.datastructures import Headers
from websockets.http11 import Response


class Broadcaster:
    def __init__(self, page, *, bind_host="127.0.0.1", ipad=False):
        self.bind_host = bind_host
        self.base_path = f"/{secrets.token_urlsafe(6)}/" if ipad else "/"
        self.assets = {
            "/": ("text/html; charset=utf-8", page.read_bytes()),
            "/fonts/Jua-Regular.ttf": ("font/ttf", (page.parent / "fonts" / "Jua-Regular.ttf").read_bytes()),
        }
        self.clients = set()
        self.preview_lock = threading.Lock()
        self.pending_preview = None
        self.connected = threading.Event()
        self.reset_requested = threading.Event()
        self.ready = Future()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.origin = self.ready.result()
        return self

    def __exit__(self, *_):
        self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join()

    def _run(self):
        try:
            asyncio.run(self._serve())
        except Exception as error:
            if self.ready.done():
                raise
            self.ready.set_exception(error)

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.stop = asyncio.Event()
        async with serve(
            self._handle, self.bind_host, 0, process_request=self._route,
            close_timeout=1, max_size=1024, compression=None,
        ) as server:
            host, port = server.sockets[0].getsockname()
            self.host = f"{host}:{port}"
            self.http_origin = f"http://{self.host}"
            self.ready.set_result(self.http_origin + self.base_path)
            await self.stop.wait()

    def _route(self, connection, request):
        if request.headers.get_all("Host") != [self.host]:
            return connection.respond(HTTPStatus.BAD_REQUEST, "Invalid host")
        if not request.path.startswith(self.base_path):
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found")
        path = "/" + request.path[len(self.base_path):]
        if path == "/ws":
            if request.headers.get_all("Origin") == [self.http_origin]:
                return None
            return connection.respond(HTTPStatus.FORBIDDEN, "Invalid origin")
        asset = self.assets.get(path)
        if asset is None:
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found")
        content_type, body = asset
        headers = Headers([
            ("Content-Type", content_type),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
        ])
        return Response(HTTPStatus.OK, "OK", headers, body)

    async def _handle(self, websocket):
        self.clients.add(websocket)
        self.connected.set()
        try:
            async for raw in websocket:
                try:
                    message = json.loads(raw)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(message, dict) and message.get("type") == "reset":
                    self.reset_requested.set()
        finally:
            self.clients.discard(websocket)
            if not self.clients:
                self.connected.clear()

    def publish(self, state):
        data = json.dumps(state, ensure_ascii=False)
        self.loop.call_soon_threadsafe(broadcast, self.clients, data)

    def publish_preview(self, jpeg):
        with self.preview_lock:
            schedule = self.pending_preview is None
            self.pending_preview = jpeg
        if schedule:
            self.loop.call_soon_threadsafe(self._flush_preview)

    def _flush_preview(self):
        with self.preview_lock:
            jpeg = self.pending_preview
            self.pending_preview = None
        clients = [client for client in self.clients if client.transport.get_write_buffer_size() < 131072]
        broadcast(clients, jpeg)
