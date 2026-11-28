"""Test setup for the DDP stream tests."""
from __future__ import annotations

from pathlib import Path
import sys

# converter.py falls back to top-level imports when it is not loaded as part of
# the package. Loading it that way keeps these tests free of Home Assistant.
COMPONENT_DIR = Path(__file__).parent.parent / "custom_components" / "ha_ddp2wled"
sys.path.insert(0, str(COMPONENT_DIR))
