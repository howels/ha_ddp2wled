"""Tests for DDP stream stability in the converter and the DDP client."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import json
import socket
import struct
from typing import Any
from unittest.mock import AsyncMock

from aiohttp import web
from PIL import Image
import pytest

import converter
from converter import DDP2WLEDAPI, ProcessingOptions
import ddp
from ddp import DDPClient

WIDTH = 64
HEIGHT = 64
HEADER = struct.Struct("!BBBBLH")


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


def test_persist_skipped_when_locked(
    fake_ddp: type[FakeDDPClient], image_path: str
) -> None:
    """The realtime lock holds the frame, so no state write happens."""

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path, keepalive_seconds=0)
        assert await _send(api, image_path, keepalive_seconds=0.3, keepalive_interval=0.1)
        await asyncio.sleep(0.5)
        await api.async_close()

    run(scenario())

    assert fake_ddp.persists == 0


def test_persist_runs_when_prepare_fails(
    fake_ddp: type[FakeDDPClient], image_path: str
) -> None:
    """Without the lock, the final frame is written to the segment."""
    fake_ddp.prepare_result = False

    async def scenario() -> None:
        api = DDP2WLEDAPI()
        assert await _send(api, image_path, keepalive_seconds=0)
        assert fake_ddp.persists == 1
        assert await _send(api, image_path, keepalive_seconds=0.3, keepalive_interval=0.1)
        await asyncio.sleep(0.5)
        await api.async_close()

    run(scenario())

    assert fake_ddp.persists == 2
    # Prepare is retried for every frame while it keeps failing.
    assert fake_ddp.prepare_calls == 2


def test_processing_output_size(image_path: str) -> None:
    """Processing returns one RGB24 triplet per pixel and scales brightness."""
    with open(image_path, "rb") as file:
        data = file.read()

    full = DDP2WLEDAPI._process_image(
        data, 16, 16, ProcessingOptions(brightness=255, gamma=1.0, auto_bright=False)
    )
    half = DDP2WLEDAPI._process_image(
        data, 16, 16, ProcessingOptions(brightness=128, gamma=1.0, auto_bright=False)
    )

    assert len(full) == 16 * 16 * 3
    assert len(half) == len(full)
    factor = 128 / 255
    assert half == bytes(int(value * factor) for value in full)


def test_processing_rejects_invalid_image() -> None:
    """Invalid image data raises ValueError."""
    with pytest.raises(ValueError):
        DDP2WLEDAPI._process_image(b"not an image", 16, 16, ProcessingOptions())


def _udp_listener() -> tuple[socket.socket, int]:
    """Bind a UDP socket on an ephemeral loopback port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(1)
    return sock, sock.getsockname()[1]


def _read_packets(sock: socket.socket, count: int) -> list[bytes]:
    """Read a fixed number of datagrams."""
    return [sock.recvfrom(2048)[0] for _ in range(count)]


def test_ddp_packets_cover_the_frame() -> None:
    """A 64x64 frame is 9 packets with the push flag on the last one only."""
    rgb = bytes(i % 251 for i in range(WIDTH * HEIGHT * 3))
    sock, port = _udp_listener()
    try:
        client = DDPClient("127.0.0.1", port)
        assert run(client.send_image(rgb, WIDTH, HEIGHT))
        packets = _read_packets(sock, 9)
    finally:
        sock.close()

    rebuilt = bytearray(len(rgb))
    pushes = []
    for packet in packets:
        flags, _seq, data_type, _dest, offset, length = HEADER.unpack(packet[:10])
        assert data_type == ddp.DDP_TYPE_RGB24
        assert len(packet) == 10 + length
        rebuilt[offset : offset + length] = packet[10:]
        pushes.append(bool(flags & ddp.DDP_FLAGS_PUSH))

    assert bytes(rebuilt) == rgb
    assert pushes == [False] * 8 + [True]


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


def test_hostname_is_resolved_once() -> None:
    """The address is cached across sends and cleared by a failed send."""
    rgb = bytes(8 * 8 * 3)
    sock, port = _udp_listener()
    try:
        client = DDPClient("localhost", port)

        async def scenario() -> list[tuple[str, int]]:
            loop = asyncio.get_running_loop()
            calls: list[tuple[str, int]] = []
            original = loop.getaddrinfo

            async def counting(host: str, port: int, **kwargs: Any) -> Any:
                calls.append((host, port))
                return await original(host, port, **kwargs)

            loop.getaddrinfo = counting  # type: ignore[method-assign]
            for _ in range(3):
                await client.send_image(rgb, 8, 8)
            return calls

        calls = run(scenario())
    finally:
        sock.close()

    assert calls == [("localhost", port)]


def _wled_apply_individual_leds(leds: list[tuple[int, int, int]], seg_i: list[Any]) -> None:
    """Mirror the parsing of the `i` array in WLED deserializeSegment."""
    start = stop = 0
    state = 0
    for item in seg_i:
        if isinstance(item, int):
            if not state:
                start = abs(item)
            else:
                stop = abs(item)
            state += 1
            continue
        if isinstance(item, list):
            # WLED copies the elements of the array as integers
            rgb = [value if isinstance(value, int) else 0 for value in item][:3]
            rgb += [0] * (3 - len(rgb))
        else:
            rgb = [int(item[idx : idx + 2], 16) for idx in (0, 2, 4)]
        if state < 2 or stop <= start:
            stop = start + 1
        while start < stop:
            leds[start] = (rgb[0] & 0xFF, rgb[1], rgb[2])
            start += 1
        state = 0


def test_apply_frame_state_sets_every_pixel_in_small_requests() -> None:
    """The persist payloads rebuild the frame and stay small."""
    rgb = bytes((i * 7) % 256 for i in range(WIDTH * HEIGHT * 3))
    bodies: list[bytes] = []

    async def state(request: web.Request) -> web.Response:
        bodies.append(await request.read())
        return web.json_response({"success": True})

    async def scenario() -> bool:
        async with fake_wled(state) as host:
            return await DDPClient(host).apply_frame_state(rgb, segment_id=2)

    assert run(scenario())

    assert len(bodies) == WIDTH * HEIGHT // ddp.PERSIST_CHUNK_PIXELS
    assert max(len(body) for body in bodies) < 4096

    leds: list[tuple[int, int, int]] = [(0, 0, 0)] * (WIDTH * HEIGHT)
    for index, body in enumerate(bodies):
        payload = json.loads(body)
        segment = payload["seg"][0]
        assert segment["id"] == 2
        assert ("on" in payload) == (index == 0)
        assert ("fx" in segment) == (index == 0)
        _wled_apply_individual_leds(leds, segment["i"])

    expected = [tuple(rgb[i * 3 : i * 3 + 3]) for i in range(WIDTH * HEIGHT)]
    assert leds == expected


def test_apply_frame_state_stops_on_http_error() -> None:
    """A rejected request ends the persist and reports failure."""
    rgb = bytes(WIDTH * HEIGHT * 3)
    requests: list[int] = []

    async def state(_request: web.Request) -> web.Response:
        requests.append(1)
        return web.Response(status=500)

    async def scenario() -> bool:
        async with fake_wled(state) as host:
            return await DDPClient(host).apply_frame_state(rgb)

    assert run(scenario()) is False
    assert len(requests) == 1
