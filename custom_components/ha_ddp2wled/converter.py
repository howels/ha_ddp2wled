"""Image processing and DDP client for HA DDP2WLED."""
from __future__ import annotations

import asyncio
import io
import logging
import os

import aiohttp
from PIL import Image

try:
    # Prefer package-relative import when available (Home Assistant)
    from .ddp import DDPClient
    from .image_processing import ImageProcessor
except ImportError as err:
    # Only fall back when the ddp module itself is missing (e.g., direct test execution)
    missing = getattr(err, "name", None)
    if missing not in (None, "ddp", "ha_ddp2wled.ddp"):
        raise
    from ddp import DDPClient
    from image_processing import ImageProcessor

_LOGGER = logging.getLogger(__name__)

MIN_KEEPALIVE_INTERVAL = 0.1

# Seconds without a send after which a host is prepared again. The HTTP
# prepare call puts WLED into a realtime lock that holds the last frame until
# the stream is stopped, so it only needs repeating after a long idle gap.
PREPARE_TTL_SECONDS = 60.0

# Consecutive failed keepalive sends before the keepalive gives up
MAX_KEEPALIVE_ERRORS = 5


class DDP2WLEDAPI:
    """Client for sending images to WLED via DDP protocol."""

    def __init__(self, api_url: str = None):
        """
        Initialize the DDP client.
        
        Args:
            api_url: Ignored parameter kept for backwards compatibility.
                    This class only uses DDP protocol and doesn't need an API URL.
        """
        self._keepalive_tasks: dict[str, asyncio.Task] = {}  # Track tasks by host
        # Loop time at which each host was last prepared or refreshed
        self._prepared_hosts: dict[str, float] = {}

    async def async_close(self) -> None:
        """Cancel all running keepalive tasks."""
        await self._cancel_all_keepalive_tasks()
        self._prepared_hosts.clear()

    async def _cancel_all_keepalive_tasks(self) -> None:
        """Cancel and await all running keepalive tasks."""
        for host, task in list(self._keepalive_tasks.items()):
            if task and not task.done():
                task.cancel()
                _LOGGER.debug("Cancelled DDP keepalive task for host %s", host)
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            self._keepalive_tasks.pop(host, None)

    async def _cancel_keepalive_task(self, host: str) -> None:
        """Cancel and await keepalive task for a specific host."""
        task = self._keepalive_tasks.get(host)
        if task and not task.done():
            task.cancel()
            _LOGGER.debug("Cancelled DDP keepalive task for host %s", host)
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._keepalive_tasks.pop(host, None)

    async def stop_stream(self, wled_host: str, segment_id: int = 0, clear_display: bool = True) -> bool:
        """
        Stop DDP stream to a specific WLED device.
        
        Args:
            wled_host: IP address or hostname of WLED device
            segment_id: WLED segment ID to stop (default: 0)
            clear_display: If True, turns off live mode (restores previous state).
                          If False, stops live mode but attempts to preserve current frame.
            
        Returns:
            True if successful
        """
        _LOGGER.info("Stopping DDP stream to %s (segment %d)", wled_host, segment_id)
        
        # Cancel any keepalive task for this host
        await self._cancel_keepalive_task(wled_host)

        # The next frame must prepare the device again, even if this stop fails
        self._prepared_hosts.pop(wled_host, None)
        
        # Always need to stop the stream properly by turning off live mode
        try:
            import aiohttp
            url = f"http://{wled_host}/json/state"
            
            if clear_display:
                # Turn off live mode - this typically restores previous WLED state
                payload = {"live": False}
                log_msg = "Stopped live mode on WLED device %s (restoring previous state)"
            else:
                # Turn off live mode but try to keep current colors by setting a static effect
                # Note: This may not work as expected on all WLED versions
                payload = {"live": False, "seg": {"id": segment_id, "fx": 0}}  # fx 0 = solid color
                log_msg = "Stopped live mode on WLED device %s (attempting to preserve frame)"
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    if response.status == 200:
                        _LOGGER.debug(log_msg, wled_host)
                    else:
                        _LOGGER.warning("Failed to stop live mode on WLED device %s: HTTP %d", wled_host, response.status)
                        return False
                        
        except Exception as err:
            _LOGGER.warning("Error stopping live mode on %s: %s", wled_host, err)
            return False
        
        _LOGGER.info("Successfully stopped DDP stream to %s", wled_host)
        return True

    async def _async_prepare_stream(
        self,
        ddp_client: DDPClient,
        host: str,
        segment_id: int,
        timeout: int,
    ) -> bool:
        """
        Prepare the device once per stream and return whether it is locked.

        The HTTP prepare call sets `live: true`, which holds the realtime lock
        until `live: false`. It also resets how WLED tracks DDP push flags, so
        repeating it for every frame makes WLED draw partial frames. A host is
        prepared again only after PREPARE_TTL_SECONDS without a send, or after
        the stream has been stopped.

        Returns:
            True if the device holds the realtime lock
        """
        loop = asyncio.get_running_loop()
        now = loop.time()
        prepared_at = self._prepared_hosts.get(host)
        keepalive = self._keepalive_tasks.get(host)
        keepalive_running = keepalive is not None and not keepalive.done()

        if prepared_at is not None and (
            keepalive_running or now - prepared_at < PREPARE_TTL_SECONDS
        ):
            self._prepared_hosts[host] = now
            return True

        if await ddp_client.prepare_wled_for_ddp(segment_id, timeout=timeout):
            self._prepared_hosts[host] = now
            return True

        self._prepared_hosts.pop(host, None)
        return False

    async def _async_persist_frame(
        self,
        ddp_client: DDPClient,
        rgb_data: bytes,
        segment_id: int,
        timeout: int,
    ) -> None:
        """
        Write the final frame into the WLED segment.

        This is a fallback for devices that could not be prepared. With the
        realtime lock the frame stays on the display until the stream stops,
        and a persisted frame would freeze the segment so that it keeps the
        image after `live: false`. Callers therefore skip it when the device
        is locked.
        """
        if await ddp_client.apply_frame_state(
            rgb_data, segment_id=segment_id, timeout=timeout
        ):
            _LOGGER.info("Persisted final DDP frame to %s", ddp_client.host)
        else:
            _LOGGER.warning(
                "Could not persist final DDP frame to %s, "
                "the display may revert after the realtime timeout",
                ddp_client.host,
            )

    def _validate_image_data(self, image_data: bytes, source: str) -> None:
        """
        Validate that image data is not empty and is a valid image.
        
        Args:
            image_data: The image data bytes to validate
            source: Description of the image source (for error messages)
            
        Raises:
            ValueError: If the image data is empty or invalid
        """
        # Check if data is empty
        if not image_data or len(image_data) == 0:
            _LOGGER.error("Image data is empty from source: %s", source)
            raise ValueError(f"Image data is empty from {source}. Please check the image source.")
        
        # Validate that it's a valid image by trying to open it
        try:
            img = Image.open(io.BytesIO(image_data))
            img.load()  # Force loading to validate the image data
            _LOGGER.debug("Successfully validated image from %s: format=%s, size=%dx%d, mode=%s", 
                         source, img.format, img.width, img.height, img.mode)
        except Exception as img_err:
            _LOGGER.error("Data from %s is not a valid image: %s", source, img_err)
            raise ValueError(f"Data from {source} is not a valid image: {img_err}") from img_err

    async def _load_image_data(
        self,
        image_source: str,
        session: aiohttp.ClientSession | None = None,
    ) -> bytes:
        """
        Load image data from either a URL or local file path.
        
        Args:
            image_source: URL (http:// or https://) or local file path
            session: Optional aiohttp session (only used for URLs)
            
        Returns:
            Image data as bytes (validated to be a valid image)
            
        Raises:
            ValueError: If image source is invalid or cannot be loaded
            FileNotFoundError: If local file doesn't exist
        """
        # Check if it's a URL or local file path
        if image_source.startswith(('http://', 'https://')):
            # Load from URL
            _LOGGER.debug("Loading image from URL: %s", image_source)
            
            close_session = False
            if session is None:
                session = aiohttp.ClientSession()
                close_session = True
            
            try:
                async with session.get(image_source) as response:
                    response.raise_for_status()
                    image_data = await response.read()
                    
                # Validate the downloaded image data
                self._validate_image_data(image_data, f"URL: {image_source}")
                return image_data
            finally:
                if close_session:
                    await session.close()
        else:
            # Load from local file path
            _LOGGER.debug("Loading image from local file: %s", image_source)
            
            try:
                # Check if file exists
                if not os.path.exists(image_source):
                    _LOGGER.error("Local image file not found: %s", image_source)
                    raise FileNotFoundError(f"Image file not found: {image_source}")
                
                # Read file asynchronously using context manager
                def read_file():
                    with open(image_source, 'rb') as f:
                        return f.read()
                
                loop = asyncio.get_event_loop()
                image_data = await loop.run_in_executor(None, read_file)
                
                # Validate the loaded image data
                self._validate_image_data(image_data, f"local file: {image_source}")
                return image_data
            except FileNotFoundError:
                raise
            except Exception as err:
                _LOGGER.error("Failed to read local image file: %s", err)
                raise ValueError(f"Failed to read local image file: {err}") from err

    async def send_image_via_ddp(
        self,
        image_source: str,
        wled_host: str,
        width: int,
        height: int,
        brightness: int = 255,
        segment_id: int = 0,
        timeout: int = 10,
        session: aiohttp.ClientSession | None = None,
        keepalive_seconds: float = 60.0,
        keepalive_interval: float = 1.0,
        # Image processing parameters
        saturation: float = 1.0,
        contrast: float = 1.0,
        sharpen: float = 0.0,
        balance_r: float = 1.0,
        balance_g: float = 1.0,
        balance_b: float = 1.0,
        gamma: float = 0.5,
        auto_bright: bool = True,
        clip_hist_percent: float = 25.0,
    ) -> bool:
        """
        Send an image to WLED via DDP protocol with advanced image processing.
        
        This method loads an image from a URL or local file path, applies sophisticated
        image processing (based on WLEDVideoSync algorithms) to optimize for LED 
        displays, resizes it to the specified dimensions, converts it to RGB24 format, 
        and sends it via DDP protocol.
        
        The device is prepared once per stream through the HTTP API, which sets
        `live: true` so WLED holds the last frame. Frames and keepalive sends
        after that use DDP only. `stop_stream` ends the stream.
        
        Args:
            image_source: URL (http://, https://) or local file path of the image
            wled_host: IP address or hostname of WLED device
            width: Target width in pixels
            height: Target height in pixels
            brightness: Brightness multiplier (0-255) - applied after image processing
            segment_id: WLED segment ID (default: 0)
            timeout: Request timeout in seconds
            session: Optional aiohttp session (only used for URL downloads)
            keepalive_seconds: How long to keep re-sending the frame to avoid
                WLED reverting after its realtime timeout (0 disables keepalive)
            keepalive_interval: Seconds between keepalive sends
            
            # Image Processing Parameters (WLEDVideoSync compatible):
            saturation: Saturation adjustment (0.0-2.0, 1.0=no change)
            contrast: Contrast adjustment (0.0-2.0, 1.0=no change)  
            sharpen: Sharpening intensity (0.0-1.0, 0.0=no sharpening)
            balance_r: Red channel balance (0.0-2.0, 1.0=no change)
            balance_g: Green channel balance (0.0-2.0, 1.0=no change)
            balance_b: Blue channel balance (0.0-2.0, 1.0=no change)
            gamma: Gamma correction (0.1-2.0, 0.5=default for LEDs, 1.0=no change)
            auto_bright: Enable automatic brightness/contrast (fixes washed out images)
            clip_hist_percent: Clipping percentage for auto adjustment (0-50, typically 25)
            
        Returns:
            True if successful
            
        Raises:
            ValueError: If image processing fails
            FileNotFoundError: If local file doesn't exist
            OSError: For network errors
        """
        close_session = False
        if session is None:
            session = aiohttp.ClientSession()
            close_session = True

        try:
            # Load and validate image from URL or local file
            image_data = await self._load_image_data(image_source, session)

            # Open image with PIL for processing
            try:
                img = Image.open(io.BytesIO(image_data))
                # Note: Validation already done in _load_image_data, this is just for processing
                _LOGGER.debug("Processing image: format=%s, size=%dx%d, mode=%s", 
                             img.format, img.width, img.height, img.mode)
                             
                # Log basic image statistics for debugging black image issues
                if img.mode == 'RGB' or img.mode == 'RGBA':
                    pixels = list(img.getdata())
                    if pixels:
                        # Quick sample of pixel values for debugging
                        sample_pixels = pixels[:min(100, len(pixels))]
                        if img.mode == 'RGB':
                            all_values = [val for pixel in sample_pixels for val in pixel]
                        else:  # RGBA
                            all_values = [val for pixel in sample_pixels for val in pixel[:3]]  # Ignore alpha
                        
                        if all_values:
                            avg_brightness = sum(all_values) / len(all_values)
                            _LOGGER.debug("Original image sample stats: avg_brightness=%.1f, sample_size=%d", 
                                        avg_brightness, len(sample_pixels))
                            
                            # Warn about potentially problematic images
                            if avg_brightness > 240:
                                _LOGGER.info("Image appears very bright (avg=%.1f) - auto_bright may over-correct", avg_brightness)
                            elif avg_brightness < 15:
                                _LOGGER.info("Image appears very dark (avg=%.1f) - may result in black display", avg_brightness)
                                
            except Exception as err:
                _LOGGER.error("Failed to open image for processing: %s", err)
                raise ValueError(f"Failed to open image for processing: {err}") from err

            # Resize image to target dimensions
            _LOGGER.debug("Resizing image to %dx%d", width, height)
            img = img.resize((width, height), Image.Resampling.LANCZOS)
            
            # Convert to RGB mode (remove alpha channel if present)
            if img.mode != "RGB":
                _LOGGER.debug("Converting image from %s to RGB mode", img.mode)
                img = img.convert("RGB")
            
            # Apply WLEDVideoSync-style image processing pipeline
            # This includes gamma correction, auto brightness/contrast, and filters
            processed_img = ImageProcessor.process_image_for_led(
                img,
                saturation=saturation,
                brightness=1.0,  # Will apply legacy brightness separately
                contrast=contrast,
                sharpen=sharpen,
                balance_r=balance_r,
                balance_g=balance_g,
                balance_b=balance_b,
                gamma=gamma,
                auto_bright=auto_bright,
                clip_hist_percent=clip_hist_percent,
            )
            
            # Apply legacy brightness scaling (for compatibility)
            if brightness < 255:
                brightness_factor = brightness / 255.0
                _LOGGER.debug("Applying legacy brightness factor: %.2f", brightness_factor)
                pixels = processed_img.load()
                for y in range(height):
                    for x in range(width):
                        r, g, b = pixels[x, y]
                        pixels[x, y] = (
                            int(r * brightness_factor),
                            int(g * brightness_factor),
                            int(b * brightness_factor),
                        )
            
            # Convert image to RGB byte array
            rgb_data = processed_img.tobytes()
            
            _LOGGER.info(
                "Converted image to RGB24: %d bytes for %dx%d image",
                len(rgb_data), width, height
            )
            
            # Stop the previous keepalive before the new frame goes out. A
            # running keepalive would otherwise interleave packets of the old
            # frame with the new one.
            await self._cancel_keepalive_task(wled_host)

            ddp_client = DDPClient(wled_host)
            locked = await self._async_prepare_stream(
                ddp_client, wled_host, segment_id, timeout
            )
            success = await ddp_client.send_image(
                rgb_data,
                width,
                height,
                segment_id=segment_id,
                timeout=timeout,
                prepare_device=False,  # Prepared once per stream above
            )

            if success:
                _LOGGER.info("Successfully sent image via DDP to %s", wled_host)

                # Keep sending the frame periodically so WLED does not revert
                # after its realtime timeout when it holds no realtime lock.
                if keepalive_seconds > 0 and keepalive_interval >= MIN_KEEPALIVE_INTERVAL:
                    self._start_keepalive(
                        ddp_client,
                        rgb_data,
                        width,
                        height,
                        segment_id=segment_id,
                        timeout=timeout,
                        keepalive_seconds=keepalive_seconds,
                        keepalive_interval=keepalive_interval,
                        persist_when_done=not locked,
                    )
                elif not locked:
                    await self._async_persist_frame(
                        ddp_client, rgb_data, segment_id, timeout
                    )
            else:
                _LOGGER.error("Failed to send image via DDP to %s", wled_host)

            return success

        except aiohttp.ClientError as err:
            _LOGGER.error("Network error downloading image: %s", err)
            raise
        except Exception as err:
            _LOGGER.error("Error sending image via DDP: %s", err)
            raise
        finally:
            if close_session:
                await session.close()

    def _start_keepalive(
        self,
        ddp_client: DDPClient,
        rgb_data: bytes,
        width: int,
        height: int,
        *,
        segment_id: int,
        timeout: int,
        keepalive_seconds: float,
        keepalive_interval: float,
        persist_when_done: bool,
    ) -> None:
        """Start the background task that re-sends the frame over DDP only."""
        host = ddp_client.host
        loop = asyncio.get_running_loop()

        async def _keepalive() -> None:
            end_time = loop.time() + keepalive_seconds
            sends = 0
            errors = 0
            try:
                while loop.time() < end_time:
                    try:
                        await ddp_client.send_image(
                            rgb_data,
                            width,
                            height,
                            segment_id=segment_id,
                            timeout=timeout,
                            prepare_device=False,
                        )
                        sends += 1
                        errors = 0
                    except OSError as err:
                        # One lost send is recoverable, so only stop after
                        # several in a row.
                        errors += 1
                        _LOGGER.debug(
                            "DDP keepalive send failed (%d/%d): %s",
                            errors, MAX_KEEPALIVE_ERRORS, err,
                        )
                        if errors >= MAX_KEEPALIVE_ERRORS:
                            _LOGGER.warning(
                                "DDP keepalive to %s stopped after %d failed sends",
                                host, errors,
                            )
                            break

                    remaining = end_time - loop.time()
                    if remaining <= 0:
                        break
                    await asyncio.sleep(min(keepalive_interval, remaining))
            except asyncio.CancelledError:
                _LOGGER.debug("DDP keepalive task cancelled")
                raise
            finally:
                _LOGGER.debug(
                    "DDP keepalive finished after %d refreshes (%.1fs window)",
                    sends,
                    keepalive_seconds,
                )
            # A cancelled keepalive re-raises above, so this only runs when the
            # window ends or the keepalive gives up.
            if persist_when_done:
                await self._async_persist_frame(
                    ddp_client, rgb_data, segment_id, timeout
                )

        task = asyncio.create_task(_keepalive())

        def _on_keepalive_done(completed: asyncio.Task) -> None:
            if completed.cancelled():
                _LOGGER.debug("DDP keepalive task cancelled")
            elif exc := completed.exception():
                _LOGGER.debug("DDP keepalive task finished with error: %s", exc)
            else:
                _LOGGER.debug("DDP keepalive task finished cleanly")
            # A newer task may already be registered for this host
            if self._keepalive_tasks.get(host) is completed:
                self._keepalive_tasks.pop(host, None)

        task.add_done_callback(_on_keepalive_done)
        self._keepalive_tasks[host] = task
        _LOGGER.info(
            "Keeping DDP frame alive for %.1f seconds (interval %.2f)",
            keepalive_seconds,
            keepalive_interval,
        )


# Maintain backwards compatibility with old class name
PixelMagicToolAPI = DDP2WLEDAPI