"""User-editable settings for the Penang ROMS analysis workspace."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Put roms_penang_his.nc here, or replace this with an absolute path.
DATA_FILE = ROOT / "data" / "roms_penang_his.nc"
FIGURE_DIR = ROOT / "figures"
TABLE_DIR = ROOT / "derived"

# George Town / northeast Penang. Change to your station of interest.
STATION_NAME = "George_Town"
STATION_LON = 100.3288
STATION_LAT = 5.4141

# Python indexing: -1 is near-surface and 0 is near-bottom for this file.
SURFACE_INDEX = -1
BOTTOM_INDEX = 0
MAP_TIME_INDEX = 0

# Plotting and animation controls.
FIGURE_DPI = 180
QUIVER_STRIDE = 2
ANIMATION_VARIABLE = "temp"
ANIMATION_LEVEL = "surface"
ANIMATION_FRAME_STEP = 6
ANIMATION_FPS = 8

# Current animation: speed shading plus rotated east/north arrows.
CURRENT_ANIMATION_LEVEL = "surface"
CURRENT_ANIMATION_FRAME_STEP = 6
CURRENT_ANIMATION_FPS = 8
CURRENT_ANIMATION_QUIVER_STRIDE = 2

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
