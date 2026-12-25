"""Public dashboard widget API.

The implementation is split into focused modules; this module keeps the
imports used by the app, tests, and screenshot tools stable.
"""

from .dashboard_common import *
from .dashboard_host import HostPanel
from .dashboard_panels import ChartPanel, CommandRibbon, ControlDock, HintFooter, Meters, StatusStrip
from .dashboard_requests import RequestTable
from .dashboard_tiles import (
    CompactGpuStrip,
    CurvePreview,
    HeroBand,
    HeroCard,
    HeroStrip,
    Tile,
    TileGrid,
)

__all__ = [
    "ChartPanel",
    "CompactGpuStrip",
    "CommandRibbon",
    "ControlDock",
    "CurvePreview",
    "HeroBand",
    "HeroCard",
    "HintFooter",
    "HeroStrip",
    "HostPanel",
    "Meters",
    "RequestTable",
    "StatusStrip",
    "Tile",
    "TileGrid",
]
