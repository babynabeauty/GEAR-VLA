# GearVLA adapts the OpenPI WebSocket serving protocol and error handling.
# Local changes add policy reset and background lifecycle management.
# OpenPI is licensed under Apache-2.0. See THIRD_PARTY_NOTICES.md.

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import http
import logging
import socket
import threading
import time
import traceback
from typing import Any, Iterator

import websockets
import websockets.asyncio.server as websocket_server
import websockets.frames

from .serialization import Packer, unpackb


logger = logging.getLogger(__name__)


class WebSocketPolicyServer:
    def __init__(
        self,
        *,
        policy: Any,
        host: str = "0.0.0.0",
        port: int = 7000,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.policy = policy
        self.host = host
        self.port = int(port)
        self.metadata = metadata or {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None

    async def _handler(self, websocket: websocket_server.ServerConnection) -> None:
        packer = Packer()
        await websocket.send(packer.pack(self.metadata))
        previous_total_s: float | None = None
        while True:
            try:
                started = time.monotonic()
                observation = unpackb(await websocket.recv())
                if observation.get("__gear_vla_command__") == "reset":
                    reset = getattr(self.policy, "reset", None)
                    if callable(reset):
                        reset()
                    response = {"status": "ok"}
                else:
                    infer_started = time.monotonic()
                    response = self.policy.infer(observation)
                    infer_s = time.monotonic() - infer_started
                    response["server_timing"] = {"infer_ms": infer_s * 1000.0}
                if previous_total_s is not None:
                    response.setdefault("server_timing", {})["prev_total_ms"] = (
                        previous_total_s * 1000.0
                    )
                await websocket.send(packer.pack(response))
                previous_total_s = time.monotonic() - started
            except websockets.ConnectionClosed:
                return
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Policy inference failed.",
                )
                raise

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        bound_socket: socket.socket | None = None
        host: str | None = self.host
        port: int | None = self.port
        if self.port == 0:
            bound_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            bound_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            bound_socket.bind((self.host, 0))
            bound_socket.listen()
            bound_socket.setblocking(False)
            self.port = int(bound_socket.getsockname()[1])
            host = None
            port = None
        async with websocket_server.serve(
            self._handler,
            host,
            port,
            sock=bound_socket,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            del server
            self._ready.set()
            await self._stop_event.wait()

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    def stop(self) -> None:
        if self._loop is None or self._stop_event is None:
            return
        self._loop.call_soon_threadsafe(self._stop_event.set)

    @contextmanager
    def serve_in_background(self, *, startup_timeout_s: float = 5.0) -> Iterator[None]:
        if self._thread is not None:
            raise RuntimeError("WebSocket policy server is already running.")
        self._ready.clear()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        if not self._ready.wait(startup_timeout_s):
            raise TimeoutError("WebSocket policy server did not start in time.")
        try:
            yield
        finally:
            self.stop()
            self._thread.join(timeout=startup_timeout_s)
            self._thread = None


def _health_check(
    connection: websocket_server.ServerConnection,
    request: websocket_server.Request,
) -> websocket_server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


__all__ = ["WebSocketPolicyServer"]
