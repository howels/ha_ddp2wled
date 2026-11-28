"""Tests for DDP stream stability in the converter and the DDP client."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import socket
from typing import Any
from unittest.mock import AsyncMock

from aiohttp import web
from PIL import Image
import pytest

import converter
from converter import DDP2WLEDAPI
from ddp import DDPClient

WIDTH = 64
HEIGHT = 64


class FakeDDPClient:
    """Record the calls the converter makes instead of using the network."""

    prepare_result = True
    fail_sends = 0
    prepare_calls = 0
    sends = 0
    persists = 0
    prepare_device_args: list[bool] = []

    def __init__(self, host: str) -> None:
        self.host = host

    async def prepare_wled_for_ddp(self, segment_id: int = 0, timeout: int = 5) -> bool:
        FakeDDPClient.prepare_calls += 1
        return FakeDDPClient.prepare_result

    async def send_image(self, rgb_data: bytes, width: int, height: int, **kwargs: Any) -> bool:
        FakeDDPClient.sends += 1
        FakeDDPClient.prepare_device_args.append(kwargs["prepare_device"])
        if FakeDDPClient.fail_sends > 0:
            FakeDDPClient.fail_sends -= 1
            raise OSError("simulated send failure")
        return True

    async def apply_frame_state(self, rgb_data: bytes, **kwargs: Any) -> bool:
        FakeDDPClient.persists += 1
        return True


@pytest.fixture(autouse=True)
def fake_ddp(monkeypatch: pytest.MonkeyPatch) -> type[FakeDDPClient]:
    """Replace the DDP client used by the converter and reset its counters."""
    FakeDDPClient.prepare_result = True
    FakeDDPClient.fail_sends = 0
    FakeDDPClient.prepare_calls = 0
    FakeDDPClient.sends = 0
    FakeDDPClient.persists = 0
    FakeDDPClient.prepare_device_args = []
    monkeypatch.setattr(converter, "DDPClient", FakeDDPClient)
    return FakeDDPClient


@asynccontextmanager
async def fake_wled(
    handler: Callable[[web.Request], Awaitable[web.Response]],
) -> AsyncIterator[str]:
    """Serve /json/state on a loopback port and yield its host:port."""
    app = web.Application()
    app.router.add_post("/json/state", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"127.0.0.1:{site._server.sockets[0].getsockname()[1]}"  # type: ignore[union-attr]
    finally:
        await runner.cleanup()


@pytest.fixture
def image_path(tmp_path: Any) -> str:
    """Return the path of a small gradient PNG."""
    img = Image.new("RGB", (32, 32))
    img.putdata([(x * 8, y * 8, 128) for y in range(32) for x in range(32)])
    path = tmp_path / "art.png"
    img.save(path)
    return str(path)


async def _send(api: DDP2WLEDAPI, image_path: str, host: str = "wled.test", **kwargs: Any) -> bool:
    """Send the test image with a short keepalive."""
    params: dict[str, Any] = {
        "image_source": image_path,
        "wled_host": host,
        "width": WIDTH,
        "height": HEIGHT,
        "keepalive_seconds": 0.5,
        "keepalive_interval": 0.1,
    }
    params.update(kwargs)
    return await api.send_image_via_ddp(**params)


def run(coro: Awaitable[Any]) -> Any:
    """Run a coroutine to completion."""
    return asyncio.run(coro)  # type: ignore[arg-type]


def test_keepalive_never_prepares(fake_ddp: type[FakeDDPClient], image_path: str) -> None:
    """Keepalive ticks send DDP only, and the device is prepared once."""

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path)
        await asyncio.sleep(0.7)
        await api.async_close()

    run(scenario())

    assert fake_ddp.prepare_calls == 1
    assert fake_ddp.sends >= 4
    assert fake_ddp.prepare_device_args
    assert not any(fake_ddp.prepare_device_args)


def test_new_frame_within_ttl_does_not_prepare_again(
    fake_ddp: type[FakeDDPClient], image_path: str
) -> None:
    """A track change inside the TTL sends the frame without an HTTP prepare."""

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path)
        assert await _send(api, image_path)
        assert await _send(api, image_path)
        await api.async_close()

    run(scenario())

    assert fake_ddp.prepare_calls == 1


def test_prepare_again_after_ttl(
    fake_ddp: type[FakeDDPClient], image_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long idle gap prepares the device again."""
    monkeypatch.setattr(converter, "PREPARE_TTL_SECONDS", 0.2)

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path, keepalive_seconds=0)
        await asyncio.sleep(0.3)
        assert await _send(api, image_path, keepalive_seconds=0)
        await api.async_close()

    run(scenario())

    assert fake_ddp.prepare_calls == 2


def test_hosts_are_prepared_separately(
    fake_ddp: type[FakeDDPClient], image_path: str
) -> None:
    """Each host keeps its own prepare state."""

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path, host="one.test", keepalive_seconds=0)
        assert await _send(api, image_path, host="two.test", keepalive_seconds=0)
        assert await _send(api, image_path, host="one.test", keepalive_seconds=0)
        await api.async_close()

    run(scenario())

    assert fake_ddp.prepare_calls == 2


def test_stop_stream_forces_prepare(
    fake_ddp: type[FakeDDPClient], image_path: str
) -> None:
    """The first frame after stop_stream prepares the device again."""
    posts: list[dict[str, Any]] = []

    async def state(request: web.Request) -> web.Response:
        posts.append(await request.json())
        return web.json_response({"success": True})

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        async with fake_wled(state) as host:
            try:
                assert await _send(api, image_path, host=host, keepalive_seconds=0)
                assert fake_ddp.prepare_calls == 1
                assert await api.stop_stream(host)
                assert await _send(api, image_path, host=host, keepalive_seconds=0)
                assert fake_ddp.prepare_calls == 2
            finally:
                await api.async_close()

    run(scenario())

    assert posts == [{"live": False}]


def test_new_image_replaces_keepalive_before_sending(image_path: str) -> None:
    """Only one keepalive task runs per host, so frames never interleave."""

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path, keepalive_seconds=5)
        first = api._keepalive_tasks["wled.test"]
        assert await _send(api, image_path, keepalive_seconds=5)
        second = api._keepalive_tasks["wled.test"]
        await asyncio.sleep(0)
        assert first.cancelled() or first.done()
        assert second is not first
        # The callback of the first task must not unregister the second.
        await asyncio.sleep(0.05)
        assert api._keepalive_tasks["wled.test"] is second
        await api.async_close()

    run(scenario())


def test_keepalive_survives_transient_send_errors(
    fake_ddp: type[FakeDDPClient], image_path: str
) -> None:
    """A few failed sends in a row do not end the keepalive."""

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path)
        fake_ddp.fail_sends = 2
        await asyncio.sleep(0.45)
        await api.async_close()

    run(scenario())

    # One initial send, then two failures, then successful ticks.
    assert fake_ddp.sends >= 5


def test_keepalive_stops_after_repeated_errors(
    fake_ddp: type[FakeDDPClient], image_path: str
) -> None:
    """The keepalive gives up after MAX_KEEPALIVE_ERRORS failures in a row."""

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path, keepalive_seconds=5)
        fake_ddp.fail_sends = 1000
        await asyncio.sleep(0.8)
        assert "wled.test" not in api._keepalive_tasks
        await api.async_close()

    run(scenario())

    assert 1000 - fake_ddp.fail_sends == converter.MAX_KEEPALIVE_ERRORS


def _udp_listener() -> tuple[socket.socket, int]:
    """Bind a UDP socket on an ephemeral loopback port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(1)
    return sock, sock.getsockname()[1]


def test_send_image_honours_prepare_device() -> None:
    """The HTTP prepare call only happens when prepare_device is true."""
    rgb = bytes(16 * 16 * 3)
    sock, port = _udp_listener()
    try:
        client = DDPClient("127.0.0.1", port)
        client.prepare_wled_for_ddp = AsyncMock(return_value=True)  # type: ignore[method-assign]

        assert run(client.send_image(rgb, 16, 16))
        assert run(client.send_image(rgb, 16, 16, prepare_device=False))
        client.prepare_wled_for_ddp.assert_not_awaited()

        assert run(client.send_image(rgb, 16, 16, prepare_device=True))
        client.prepare_wled_for_ddp.assert_awaited_once()
    finally:
        sock.close()
