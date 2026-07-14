"""Generate the numbered tutorial notebooks. Run after editing this file."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(exist_ok=True)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": text.strip().splitlines(True),
    }


SETUP = """
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as cfg
import roms_tools as rt

ds = rt.open_roms(cfg.DATA_FILE)
print(f"Opened {cfg.DATA_FILE.name}: {dict(ds.sizes)}")
"""


def save(name, title, intro, cells):
    notebook = {
        "cells": [md(f"# {title}\n\n{intro}"), code(SETUP), *cells, code("ds.close()")],
        "metadata": {
            "kernelspec": {"display_name": "Python (wrf_env4)", "language": "python", "name": "wrf_env4"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    (NOTEBOOK_DIR / name).write_text(json.dumps(notebook, indent=1), encoding="utf-8")


save("01_Dataset_Overview.ipynb", "01 — Dataset overview",
     "Inspect dimensions, time coverage, variables, provenance, and the Penang domain before interpreting results.", [
    code("ds"),
    code("summary = pd.Series(rt.dataset_summary(ds), name='value')\ndisplay(summary)\nsummary.to_csv(cfg.TABLE_DIR / 'dataset_summary.csv', header=True)"),
    code("inventory = rt.variable_inventory(ds)\ndisplay(inventory)\ninventory.to_csv(cfg.TABLE_DIR / 'variable_inventory.csv', index=False)"),
    md("## Run provenance\n\nThese attributes reveal that the grid is Penang, initial/boundary data are HYCOM, atmospheric forcing is MERRA, and the retained `UPWELLING` title is the parent compile-time application."),
    code("""keys = ['title','type','grd_file','ini_file','NLM_LBC','NLM_TADV','CPP_options','history']
for key in keys:
    print(f"\\n{key}:\\n{ds.attrs.get(key, 'not recorded')}")"""),
    code("fig, ax = plt.subplots(figsize=(8, 7))\nax.pcolormesh(ds.lon_rho, ds.lat_rho, ds.get('mask_rho', xr.ones_like(ds.lon_rho)), shading='auto')\nax.scatter(cfg.STATION_LON, cfg.STATION_LAT, marker='*', s=120, c='red', label=cfg.STATION_NAME)\nax.set(xlabel='Longitude', ylabel='Latitude', title='Penang ROMS domain')\nax.set_aspect('equal'); ax.legend(); fig.tight_layout()\nrt.save_figure(fig, cfg.FIGURE_DIR / '01_domain.png', cfg.FIGURE_DPI)\nplt.show()"),
])

save("02_Bathymetry.ipynb", "02 — Bathymetry and wet/dry mask",
     "Check depth, coastline, wet cells, and whether shallow tidal-flat cells are represented.", [
    code("if 'h' not in ds: raise KeyError('This notebook requires h')\nwet = ds.h.where(ds.get('mask_rho', 1) > 0)\nprint(wet.to_series().describe())"),
    code("fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)\nrt.plot_map(ds, 'h', ax=axes[0], cmap='terrain', title='Bathymetry')\nmask = ds.get('mask_rho', xr.ones_like(ds.lon_rho))\nm = axes[1].pcolormesh(ds.lon_rho, ds.lat_rho, mask, shading='auto', cmap='Blues')\naxes[1].set(title='ROMS rho-cell mask (1=water, 0=land)', xlabel='Longitude', ylabel='Latitude')\naxes[1].set_aspect('equal')\nrt.save_figure(fig, cfg.FIGURE_DIR / '02_bathymetry_mask.png', cfg.FIGURE_DPI)\nplt.show()"),
    code("bins = [0, 2, 5, 10, 20, 50, np.inf]\nlabels = ['0–2','2–5','5–10','10–20','20–50','>50']\ndepth_classes = pd.cut(wet.values.ravel(), bins=bins, labels=labels)\ndisplay(pd.Series(depth_classes).value_counts().sort_index().rename('rho cells'))"),
])

save("03_Surface_Maps.ipynb", "03 — Surface and bottom maps",
     "Map temperature, salinity, density anomaly, and sea-surface elevation at a selected output time.", [
    code("print('Edit MAP_TIME_INDEX in config.py; current value:', cfg.MAP_TIME_INDEX)"),
    code("variables = [name for name in ['temp','salt','rho'] if name in ds]\nfig, axes = plt.subplots(len(variables), 2, figsize=(13, 5*len(variables)), squeeze=False, constrained_layout=True)\nfor row, name in enumerate(variables):\n    rt.plot_map(ds, name, cfg.MAP_TIME_INDEX, 'surface', ax=axes[row,0], cmap='turbo')\n    rt.plot_map(ds, name, cfg.MAP_TIME_INDEX, 'bottom', ax=axes[row,1], cmap='turbo')\nrt.save_figure(fig, cfg.FIGURE_DIR / '03_surface_bottom_fields.png', cfg.FIGURE_DPI)\nplt.show()"),
    code("if 'zeta' in ds:\n    fig, ax = plt.subplots(figsize=(8,7))\n    rt.plot_map(ds, 'zeta', cfg.MAP_TIME_INDEX, ax=ax, cmap='RdBu_r')\n    rt.save_figure(fig, cfg.FIGURE_DIR / '03_sea_surface_height.png', cfg.FIGURE_DPI)\n    plt.show()"),
    md("The last `s_rho` index is near-surface and index 0 is near-bottom in this dataset. They are terrain-following layers, not fixed metre depths."),
])

save("04_Current_Analysis.ipynb", "04 — Currents",
     "Interpolate staggered u/v velocities to rho cells, rotate them east/north when `angle` exists, and plot magnitude plus vectors.", [
    code("east, north, speed = rt.currents_at_rho(ds, cfg.MAP_TIME_INDEX, 'surface')\ndisplay(speed)\nprint('Speed range:', float(speed.min()), 'to', float(speed.max()), speed.attrs.get('units'))"),
    code("fig, ax = plt.subplots(figsize=(9,7))\nrt.plot_currents(ds, cfg.MAP_TIME_INDEX, 'surface', stride=cfg.QUIVER_STRIDE, ax=ax)\nrt.save_figure(fig, cfg.FIGURE_DIR / '04_surface_currents.png', cfg.FIGURE_DPI)\nplt.show()"),
    code("fig, axes = plt.subplots(1,2,figsize=(14,6),constrained_layout=True)\nrt.plot_currents(ds, cfg.MAP_TIME_INDEX, 'surface', stride=cfg.QUIVER_STRIDE, ax=axes[0])\nrt.plot_currents(ds, cfg.MAP_TIME_INDEX, 'bottom', stride=cfg.QUIVER_STRIDE, ax=axes[1])\nrt.save_figure(fig, cfg.FIGURE_DIR / '04_surface_bottom_currents.png', cfg.FIGURE_DPI)\nplt.show()"),
])

save("05_Time_Series.ipynb", "05 — Point time series",
     "Extract the nearest wet model cell to the configured Penang station and save a CSV.", [
    code("series = {}\nlocation = None\nfor name in ['temp','salt','zeta','rho']:\n    if name in ds:\n        x, mlon, mlat = rt.extract_point(ds, name, cfg.STATION_LON, cfg.STATION_LAT, level='surface')\n        series[name] = x.values\n        location = (mlon, mlat)\nprint('Nearest model point:', location)"),
    code("east, north, speed = rt.currents_at_rho(ds, None, 'surface')\nindices, mlon, mlat = rt.nearest_grid_cell(ds, cfg.STATION_LON, cfg.STATION_LAT)\nseries['eastward_velocity'] = east.isel(indices).values\nseries['northward_velocity'] = north.isel(indices).values\nseries['current_speed'] = speed.isel(indices).values\ntable = pd.DataFrame(series, index=pd.to_datetime(ds[rt.time_name(ds)].values))\ntable.index.name = 'time'\ntable.to_csv(cfg.TABLE_DIR / f'{cfg.STATION_NAME}_surface_timeseries.csv')\ndisplay(table.describe())"),
    code("axes = table.plot(subplots=True, figsize=(12, 2.5*len(table.columns)), grid=True, legend=False)\nplt.suptitle(f'{cfg.STATION_NAME}: nearest wet cell {mlat:.4f}°N, {mlon:.4f}°E', y=1.01)\nplt.tight_layout()\nrt.save_figure(plt.gcf(), cfg.FIGURE_DIR / '05_station_timeseries.png', cfg.FIGURE_DPI)\nplt.show()"),
])

save("06_Vertical_Profiles.ipynb", "06 — Physical-depth profiles",
     "Convert ROMS sigma levels to metres using `Vtransform`, `h`, `zeta`, `hc`, and `Cs_r`, then plot profiles.", [
    code("print('Vtransform:', ds['Vtransform'].values if 'Vtransform' in ds else ds.attrs.get('Vtransform'))\nprint('Profile time:', ds[rt.time_name(ds)].isel({rt.time_name(ds): cfg.MAP_TIME_INDEX}).values)"),
    code("names = [n for n in ['temp','salt','rho'] if n in ds]\nfig, axes = plt.subplots(1, len(names), figsize=(5*len(names),7), squeeze=False, constrained_layout=True)\nfor ax, name in zip(axes.ravel(), names):\n    rt.plot_profile(ds, name, cfg.STATION_LON, cfg.STATION_LAT, cfg.MAP_TIME_INDEX, ax=ax)\nrt.save_figure(fig, cfg.FIGURE_DIR / '06_vertical_profiles.png', cfg.FIGURE_DPI)\nplt.show()"),
    code("values, depth, mlon, mlat = rt.point_profile(ds, 'temp', cfg.STATION_LON, cfg.STATION_LAT, cfg.MAP_TIME_INDEX)\nprofile = pd.DataFrame({'depth_m': depth.values, 'temperature': values.values})\nprofile.to_csv(cfg.TABLE_DIR / 'temperature_profile.csv', index=False)\ndisplay(profile)"),
])

save("07_Hovmoller.ipynb", "07 — Time–depth Hovmöller diagrams",
     "Show water-column evolution at the station using time-varying physical depths.", [
    code("names = [n for n in ['temp','salt'] if n in ds]\nfig, axes = plt.subplots(len(names),1,figsize=(13,5*len(names)),squeeze=False,constrained_layout=True)\nfor ax, name in zip(axes.ravel(), names):\n    rt.plot_hovmoller(ds, name, cfg.STATION_LON, cfg.STATION_LAT, ax=ax, cmap='turbo')\nrt.save_figure(fig, cfg.FIGURE_DIR / '07_hovmoller.png', cfg.FIGURE_DPI)\nplt.show()"),
    md("Look for vertical gradients (stratification), rapid homogenization (mixing), and movement of temperature/salinity contours. Because depth follows the moving free surface, the plotted z coordinate varies slightly with time."),
])

save("08_Statistics.ipynb", "08 — Summary statistics and climatology",
     "Calculate compact descriptive statistics, temporal means/variability, distributions, and daily cycles for the January simulation.", [
    code("names = [n for n in ['temp','salt','rho','zeta'] if n in ds]\nstats = rt.scalar_statistics(ds, names)\nstats.to_csv(cfg.TABLE_DIR / 'scalar_statistics.csv', index=False)\ndisplay(stats)"),
    code("for name in [n for n in ['temp','salt','zeta'] if n in ds]:\n    x = rt._select_level(ds[name], 'surface')\n    mean = x.mean(rt.time_name(ds))\n    std = x.std(rt.time_name(ds))\n    fig, axes = plt.subplots(1,2,figsize=(13,5),constrained_layout=True)\n    axes[0].pcolormesh(ds.lon_rho, ds.lat_rho, mean, shading='auto', cmap='turbo'); axes[0].set_title(f'Mean surface {name}')\n    axes[1].pcolormesh(ds.lon_rho, ds.lat_rho, std, shading='auto', cmap='magma'); axes[1].set_title(f'Standard deviation: {name}')\n    for ax in axes: ax.set(xlabel='Longitude',ylabel='Latitude'); ax.set_aspect('equal')\n    rt.save_figure(fig, cfg.FIGURE_DIR / f'08_{name}_mean_std.png', cfg.FIGURE_DPI)\n    plt.show()"),
    code("x, mlon, mlat = rt.extract_point(ds, 'temp', cfg.STATION_LON, cfg.STATION_LAT, level='surface')\ntname = rt.time_name(ds)\ndaily = xr.Dataset({'mean': x.resample({tname: '1D'}).mean(), 'min': x.resample({tname: '1D'}).min(), 'max': x.resample({tname: '1D'}).max()})\ndisplay(daily.to_dataframe())\ndaily.to_dataframe().to_csv(cfg.TABLE_DIR / 'daily_surface_temperature.csv')"),
])

save("09_Animation.ipynb", "09 — Surface animation",
     "Create an MP4 with ffmpeg, or fall back to GIF. Start with a large frame step; 742 full frames can take time.", [
    code("print('Variable:', cfg.ANIMATION_VARIABLE)\nprint('Every', cfg.ANIMATION_FRAME_STEP, 'records; FPS:', cfg.ANIMATION_FPS)\nprint('Estimated frames:', int(np.ceil(ds.sizes[rt.time_name(ds)] / cfg.ANIMATION_FRAME_STEP)))"),
    code("movie = rt.make_animation(ds, cfg.ANIMATION_VARIABLE, cfg.FIGURE_DIR / f'09_{cfg.ANIMATION_VARIABLE}_animation', level=cfg.ANIMATION_LEVEL, frame_step=cfg.ANIMATION_FRAME_STEP, fps=cfg.ANIMATION_FPS)\nprint('Saved:', movie)"),
])

print(f"Created 9 notebooks in {NOTEBOOK_DIR}")
