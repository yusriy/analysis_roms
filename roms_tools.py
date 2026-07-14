"""Reusable analysis tools for a conventional ROMS history file.

Designed for roms_penang_his.nc with rho=(40, 20), 15 s-levels and
staggered u/v grids. Functions remain useful for other standard ROMS files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.animation import FFMpegWriter, PillowWriter

try:
    from xarray.coding.times import SerializationWarning
except ImportError:  # Compatibility with older xarray releases.
    SerializationWarning = RuntimeWarning

TIME_CANDIDATES = ("ocean_time", "time", "scrum_time", "time_counter")
GRID_COORDINATES = {
    "rho": ("lon_rho", "lat_rho"),
    "u": ("lon_u", "lat_u"),
    "v": ("lon_v", "lat_v"),
    "psi": ("lon_psi", "lat_psi"),
}


def open_roms(path: str | Path, chunks=None) -> xr.Dataset:
    """Open ROMS data and normalize modern cftime dates to datetime64.

    Some ROMS files measure model time from a pre-1582 reference date. Xarray
    then correctly falls back to ``cftime`` even when every output is in 2024.
    Modern dates are converted here to NumPy datetime64 so pandas, Matplotlib,
    resampling, and the notebooks work without special cftime handling.
    """
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"ROMS file not found: {path}\n"
            "Copy roms_penang_his.nc into data/ or edit DATA_FILE in config.py."
        )
    kwargs = dict(decode_times=True, mask_and_scale=True)
    if chunks is not None:
        kwargs["chunks"] = chunks
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Unable to decode time axis into full numpy.datetime64 objects.*",
            category=SerializationWarning,
        )
        ds = xr.open_dataset(path, **kwargs)

    for name in TIME_CANDIDATES:
        if name not in ds.variables:
            continue
        coordinate = ds[name]
        if coordinate.size == 0 or coordinate.dtype != object:
            continue
        first = np.asarray(coordinate.values).ravel()[0]
        if not hasattr(first, "strftime"):
            continue
        try:
            # The ns resolution used elsewhere supports approximately
            # 1678–2262; Penang's 2024 outputs are safely inside that range.
            strings = np.array([
                value.strftime("%Y-%m-%dT%H:%M:%S.%f")
                for value in np.asarray(coordinate.values).ravel()
            ])
            converted = strings.astype("datetime64[us]").reshape(coordinate.shape)
            years = converted.astype("datetime64[Y]").astype(int) + 1970
            if np.all((years >= 1678) & (years <= 2262)):
                ds = ds.assign_coords({name: (coordinate.dims, converted)})
        except (AttributeError, TypeError, ValueError, OverflowError):
            # Leave genuinely ancient/future calendars as cftime objects.
            pass
    return ds


def time_name(ds: xr.Dataset) -> str:
    for name in TIME_CANDIDATES:
        if name in ds.variables or name in ds.dims:
            return name
    raise KeyError(f"No time coordinate found; tried {TIME_CANDIDATES}")


def infer_grid(var: xr.DataArray) -> str | None:
    dims = set(var.dims)
    for grid in ("u", "v", "psi", "rho"):
        if {f"eta_{grid}", f"xi_{grid}"}.issubset(dims):
            return grid
    return None


def grid_coordinates(ds: xr.Dataset, grid: str = "rho"):
    lon_name, lat_name = GRID_COORDINATES[grid]
    if lon_name not in ds or lat_name not in ds:
        raise KeyError(f"Missing {lon_name}/{lat_name}")
    return ds[lon_name], ds[lat_name]


def variable_inventory(ds: xr.Dataset) -> pd.DataFrame:
    rows = []
    for name, var in ds.data_vars.items():
        rows.append({
            "variable": name,
            "dimensions": ", ".join(var.dims),
            "shape": " x ".join(map(str, var.shape)),
            "grid": infer_grid(var) or "",
            "long_name": var.attrs.get("long_name", ""),
            "units": var.attrs.get("units", ""),
        })
    return pd.DataFrame(rows)


def dataset_summary(ds: xr.Dataset) -> dict:
    tname = time_name(ds)
    t = pd.DatetimeIndex(pd.to_datetime(ds[tname].values))
    lon, lat = grid_coordinates(ds)
    wet = ds.get("mask_rho")
    h = ds.get("h")
    return {
        "time_name": tname,
        "records": len(t),
        "start": t[0],
        "end": t[-1],
        "median_interval": pd.Series(t).diff().median() if len(t) > 1 else None,
        "longitude_min": float(lon.min()),
        "longitude_max": float(lon.max()),
        "latitude_min": float(lat.min()),
        "latitude_max": float(lat.max()),
        "wet_rho_cells": int((wet > 0).sum()) if wet is not None else None,
        "minimum_depth_m": float(h.where(wet > 0).min()) if h is not None and wet is not None else None,
        "maximum_depth_m": float(h.where(wet > 0).max()) if h is not None and wet is not None else None,
    }


def _select_time(var: xr.DataArray, index: int):
    for name in TIME_CANDIDATES:
        if name in var.dims:
            return var.isel({name: index})
    return var


def _select_level(var: xr.DataArray, level: str | int):
    if "s_rho" not in var.dims and "s_w" not in var.dims:
        return var
    dim = "s_rho" if "s_rho" in var.dims else "s_w"
    index = -1 if level == "surface" else 0 if level == "bottom" else int(level)
    return var.isel({dim: index})


def horizontal_field(ds: xr.Dataset, name: str, time_index=0, level="surface"):
    var = _select_level(_select_time(ds[name], time_index), level).squeeze(drop=True)
    grid = infer_grid(var)
    if grid is None:
        raise ValueError(f"{name} has no recognized ROMS horizontal grid: {var.dims}")
    allowed = {f"eta_{grid}", f"xi_{grid}"}
    for dim in tuple(var.dims):
        if dim not in allowed:
            var = var.isel({dim: 0})
    if var.ndim != 2:
        raise ValueError(f"Could not reduce {name} to 2D; remaining dims: {var.dims}")
    return var


def wet_mask(ds: xr.Dataset, grid="rho"):
    name = f"mask_{grid}"
    return ds[name] > 0 if name in ds else None


def robust_limits(values, percentiles=(2, 98), symmetric=False):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    if not a.size:
        return None, None
    lo, hi = np.nanpercentile(a, percentiles)
    if symmetric:
        m = max(abs(lo), abs(hi))
        return -m, m
    if np.isclose(lo, hi):
        lo, hi = np.nanmin(a), np.nanmax(a)
    return float(lo), float(hi)


def save_figure(fig, path: str | Path | None, dpi=180):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")


def plot_map(ds, name, time_index=0, level="surface", ax=None, cmap="viridis",
             vmin=None, vmax=None, title=None, colorbar=True):
    """Plot a scalar field using its native rho/u/v/psi lon-lat grid."""
    field = horizontal_field(ds, name, time_index, level)
    grid = infer_grid(field)
    lon, lat = grid_coordinates(ds, grid)
    mask = wet_mask(ds, grid)
    if mask is not None:
        field = field.where(mask)
    if vmin is None and vmax is None:
        vmin, vmax = robust_limits(field.values)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    mesh = ax.pcolormesh(lon, lat, field, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    if colorbar:
        cb = ax.figure.colorbar(mesh, ax=ax, pad=0.02)
        units = ds[name].attrs.get("units", "")
        if units:
            cb.set_label(units)
    tname = time_name(ds)
    timestamp = ds[tname].isel({tname: time_index}).values if tname in ds[name].dims else "static"
    long_name = ds[name].attrs.get("long_name", name)
    ax.set(title=title or f"{long_name} | {level} | {timestamp}", xlabel="Longitude", ylabel="Latitude")
    ax.set_aspect("equal", adjustable="box")
    return ax, mesh


def nearest_grid_cell(ds, lon0, lat0, grid="rho"):
    lon, lat = grid_coordinates(ds, grid)
    distance2 = ((lon - lon0) * np.cos(np.deg2rad(lat0))) ** 2 + (lat - lat0) ** 2
    mask = wet_mask(ds, grid)
    if mask is not None:
        distance2 = distance2.where(mask)
    flat = int(np.nanargmin(distance2.values))
    row, col = np.unravel_index(flat, distance2.shape)
    return {lon.dims[0]: row, lon.dims[1]: col}, float(lon.values[row, col]), float(lat.values[row, col])


def extract_point(ds, name, lon0, lat0, level=None):
    """Extract data at the nearest wet native-grid point."""
    grid = infer_grid(ds[name])
    if grid is None:
        raise ValueError(f"Cannot infer grid for {name}")
    indices, model_lon, model_lat = nearest_grid_cell(ds, lon0, lat0, grid)
    result = ds[name].isel(indices)
    if level is not None:
        result = _select_level(result, level)
    return result.squeeze(drop=True), model_lon, model_lat


def _u_to_rho(u: xr.DataArray, eta_size: int, xi_size: int):
    """Interpolate xi-face velocity to all rho points (edge replicated)."""
    a = np.asarray(u)
    out = np.empty(a.shape[:-2] + (eta_size, xi_size), dtype=float)
    out[..., :, 1:-1] = 0.5 * (a[..., :, :-1] + a[..., :, 1:])
    out[..., :, 0] = a[..., :, 0]
    out[..., :, -1] = a[..., :, -1]
    return out


def _v_to_rho(v: xr.DataArray, eta_size: int, xi_size: int):
    """Interpolate eta-face velocity to all rho points (edge replicated)."""
    a = np.asarray(v)
    out = np.empty(a.shape[:-2] + (eta_size, xi_size), dtype=float)
    out[..., 1:-1, :] = 0.5 * (a[..., :-1, :] + a[..., 1:, :])
    out[..., 0, :] = a[..., 0, :]
    out[..., -1, :] = a[..., -1, :]
    return out


def currents_at_rho(ds, time_index=None, level="surface", rotate=True):
    """Return u, v and speed collocated on rho cells.

    If angle exists, u/v are rotated from grid coordinates to east/north.
    Set time_index=None to keep every time record.
    """
    u, v = ds["u"], ds["v"]
    if time_index is not None:
        u, v = _select_time(u, time_index), _select_time(v, time_index)
    u, v = _select_level(u, level), _select_level(v, level)
    eta, xi = ds.sizes["eta_rho"], ds.sizes["xi_rho"]
    ur = _u_to_rho(u, eta, xi)
    vr = _v_to_rho(v, eta, xi)
    lead_dims = tuple(d for d in u.dims if d not in ("eta_u", "xi_u"))
    dims = lead_dims + ("eta_rho", "xi_rho")
    coords = {d: u.coords[d] for d in lead_dims if d in u.coords}
    coords.update({"eta_rho": ds["lon_rho"].coords.get("eta_rho", np.arange(eta)),
                   "xi_rho": ds["lon_rho"].coords.get("xi_rho", np.arange(xi))})
    ur = xr.DataArray(ur, dims=dims, coords=coords, name="u_rho", attrs=u.attrs)
    vr = xr.DataArray(vr, dims=dims, coords=coords, name="v_rho", attrs=v.attrs)
    if rotate and "angle" in ds:
        angle = ds["angle"]
        east = ur * np.cos(angle) - vr * np.sin(angle)
        north = ur * np.sin(angle) + vr * np.cos(angle)
    else:
        east, north = ur, vr
    speed = np.hypot(east, north).rename("current_speed")
    speed.attrs.update(long_name="horizontal current speed", units=u.attrs.get("units", "m s-1"))
    mask = wet_mask(ds)
    if mask is not None:
        east, north, speed = east.where(mask), north.where(mask), speed.where(mask)
    return east.rename("eastward_velocity"), north.rename("northward_velocity"), speed


def plot_currents(ds, time_index=0, level="surface", background="speed", stride=2, ax=None):
    east, north, speed = currents_at_rho(ds, time_index, level)
    lon, lat = grid_coordinates(ds)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    if background == "speed":
        lo, hi = robust_limits(speed)
        mesh = ax.pcolormesh(lon, lat, speed, shading="auto", cmap="magma", vmin=lo, vmax=hi)
        ax.figure.colorbar(mesh, ax=ax, pad=0.02, label=speed.attrs.get("units", "m s-1"))
    elif background in ds:
        plot_map(ds, background, time_index, level, ax=ax)
    sl = (slice(None, None, stride), slice(None, None, stride))
    ax.quiver(lon.values[sl], lat.values[sl], east.values[sl], north.values[sl], color="white", scale=None)
    timestamp = ds[time_name(ds)].isel({time_name(ds): time_index}).values
    ax.set(title=f"{level.title()} currents | {timestamp}", xlabel="Longitude", ylabel="Latitude")
    ax.set_aspect("equal", adjustable="box")
    return ax


def sigma_depth(ds, point_indices=None, time_index=None, at="rho") -> xr.DataArray:
    """Calculate physical z (metres, negative downward) at s_rho or s_w.

    Implements ROMS Vtransform=1 and Vtransform=2. Keeping time_index=None
    returns time-varying depths because zeta changes with time.
    """
    sname, csname = ("s_rho", "Cs_r") if at == "rho" else ("s_w", "Cs_w")
    required = ("h", "zeta", "hc", sname, csname)
    missing = [name for name in required if name not in ds]
    if missing:
        raise KeyError(f"Cannot calculate physical depth; missing {missing}")
    h, zeta = ds["h"], ds["zeta"]
    if point_indices:
        h, zeta = h.isel(point_indices), zeta.isel(point_indices)
    if time_index is not None:
        zeta = _select_time(zeta, time_index)
    s, cs, hc = ds[sname], ds[csname], ds["hc"]
    vt = int(np.asarray(ds["Vtransform"]).item()) if "Vtransform" in ds else int(ds.attrs.get("Vtransform", 2))
    if vt == 1:
        z0 = hc * (s - cs) + cs * h
        z = z0 + zeta * (1 + z0 / h)
    elif vt == 2:
        z0 = (hc * s + h * cs) / (hc + h)
        z = zeta + (zeta + h) * z0
    else:
        raise ValueError(f"Unsupported Vtransform={vt}")
    return z.rename(f"z_{at}").assign_attrs(long_name="physical vertical coordinate", units="m")


def point_profile(ds, name, lon0, lat0, time_index=0):
    indices, mlon, mlat = nearest_grid_cell(ds, lon0, lat0, "rho")
    values = _select_time(ds[name].isel(indices), time_index).squeeze(drop=True)
    depth = sigma_depth(ds, indices, time_index, "rho")
    return values, depth, mlon, mlat


def plot_profile(ds, name, lon0, lat0, time_index=0, ax=None):
    values, depth, mlon, mlat = point_profile(ds, name, lon0, lat0, time_index)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 7))
    ax.plot(values, depth, marker="o", ms=3)
    units = ds[name].attrs.get("units", "")
    ax.set(xlabel=f"{ds[name].attrs.get('long_name', name)} ({units})", ylabel="Depth (m)",
           title=f"{mlat:.4f}°N, {mlon:.4f}°E")
    ax.grid(alpha=.3)
    return ax


def point_hovmoller(ds, name, lon0, lat0):
    indices, mlon, mlat = nearest_grid_cell(ds, lon0, lat0, "rho")
    values = ds[name].isel(indices).transpose(time_name(ds), "s_rho")
    depth = sigma_depth(ds, indices, None, "rho").transpose(time_name(ds), "s_rho")
    return values, depth, mlon, mlat


def plot_hovmoller(ds, name, lon0, lat0, ax=None, levels=24, cmap="viridis"):
    values, depth, mlon, mlat = point_hovmoller(ds, name, lon0, lat0)
    times = pd.to_datetime(ds[time_name(ds)].values)
    x = np.broadcast_to(mdates.date2num(times)[:, None], values.shape)
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))
    lo, hi = robust_limits(values.values)
    artist = ax.contourf(x, depth.values, values.values, levels=np.linspace(lo, hi, levels), cmap=cmap, extend="both")
    cb = ax.figure.colorbar(artist, ax=ax, pad=.02)
    cb.set_label(ds[name].attrs.get("units", ""))
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set(title=f"{ds[name].attrs.get('long_name', name)} | {mlat:.4f}°N, {mlon:.4f}°E",
           xlabel="Time", ylabel="Depth (m)")
    return ax


def scalar_statistics(ds, names: Iterable[str], levels=("surface", "bottom")) -> pd.DataFrame:
    """Domain/time statistics; intended for the compact Penang grid."""
    rows = []
    tname = time_name(ds)
    for name in names:
        if name not in ds:
            continue
        var = ds[name]
        requested = levels if "s_rho" in var.dims else ("2d",)
        for level in requested:
            x = _select_level(var, level) if level != "2d" else var
            grid = infer_grid(x)
            mask = wet_mask(ds, grid) if grid else None
            if mask is not None:
                x = x.where(mask)
            values = np.asarray(x.values)
            valid = values[np.isfinite(values)]
            rows.append({
                "variable": name, "level": level,
                "units": var.attrs.get("units", ""),
                "count": valid.size,
                "mean": np.mean(valid), "std": np.std(valid),
                "min": np.min(valid), "p02": np.percentile(valid, 2),
                "median": np.median(valid), "p98": np.percentile(valid, 98),
                "max": np.max(valid),
                "time_records": ds.sizes.get(tname, 0),
            })
    return pd.DataFrame(rows)


def make_animation(ds, name, output, level="surface", frame_step=6, fps=8, dpi=120):
    """Create MP4 when ffmpeg exists, otherwise an animated GIF."""
    output = Path(output)
    frames = range(0, ds.sizes[time_name(ds)], frame_step)
    sample = horizontal_field(ds, name, 0, level)
    grid = infer_grid(sample)
    lon, lat = grid_coordinates(ds, grid)
    # Fixed scale from a temporal subsample avoids flickering colors.
    sampled = _select_level(ds[name].isel({time_name(ds): slice(None, None, frame_step)}), level)
    vmin, vmax = robust_limits(sampled.values)
    fig, ax = plt.subplots(figsize=(8, 7))
    first = horizontal_field(ds, name, 0, level)
    mesh = ax.pcolormesh(lon, lat, first, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    fig.colorbar(mesh, ax=ax, label=ds[name].attrs.get("units", ""))
    ax.set(xlabel="Longitude", ylabel="Latitude")
    ax.set_aspect("equal", adjustable="box")
    title = ax.set_title("")

    def draw(i):
        field = horizontal_field(ds, name, i, level)
        mesh.set_array(np.ma.masked_invalid(field.values).ravel())
        title.set_text(f"{ds[name].attrs.get('long_name', name)} | {ds[time_name(ds)].isel({time_name(ds): i}).values}")

    try:
        writer = FFMpegWriter(fps=fps, metadata={"artist": "ROMS analysis workspace"})
        target = output.with_suffix(".mp4")
        with writer.saving(fig, str(target), dpi):
            for i in frames:
                draw(i); writer.grab_frame()
    except (FileNotFoundError, RuntimeError):
        writer = PillowWriter(fps=fps)
        target = output.with_suffix(".gif")
        with writer.saving(fig, str(target), dpi):
            for i in frames:
                draw(i); writer.grab_frame()
    plt.close(fig)
    return target


def make_current_animation(ds, output, level="surface", frame_step=6, fps=8,
                           stride=2, dpi=120, arrows=True,
                           quiver_scale=None, quiver_width=0.0025,
                           basemap=None, field_alpha=0.75):
    """Animate horizontal current speed and optional east/north vectors.

    Velocities are first interpolated from the staggered u/v grids to rho
    cells. They are rotated to geographic east/north when ``angle`` exists.
    A single speed color scale is used for the full animation. Larger
    ``quiver_scale`` values make arrows shorter. If it is omitted, the 98th
    percentile speed is scaled to about 3.5% of the axes width.

    ``basemap`` may be ``None``, ``"roms"`` (local land mask),
    ``"cartopy"`` (coastline/land), ``"positron"``, ``"osm"``, or
    ``"satellite"``. The last three use Contextily and download map tiles
    once, before animation frames are drawn.
    """
    output = Path(output)
    tname = time_name(ds)
    frame_indices = list(range(0, ds.sizes[tname], frame_step))
    if not frame_indices:
        raise ValueError("No animation frames were selected")

    # The Penang grid is compact, so retaining one surface layer for every
    # selected time is inexpensive and avoids recalculating each frame.
    east, north, speed = currents_at_rho(ds, None, level)
    east = east.isel({tname: frame_indices})
    north = north.isel({tname: frame_indices})
    speed = speed.isel({tname: frame_indices})
    lon, lat = grid_coordinates(ds)
    _, vmax = robust_limits(speed.values, percentiles=(0, 98))
    if vmax is None or vmax <= 0:
        vmax = float(np.nanmax(speed.values)) or 1.0

    if basemap == "cartopy":
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
        except ImportError as error:
            raise ImportError(
                "The cartopy basemap requires Cartopy. Install it with "
                "'conda install -c conda-forge cartopy'."
            ) from error
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    else:
        fig, ax = plt.subplots(figsize=(8, 7))
    lon_min, lon_max = float(lon.min()), float(lon.max())
    lat_min, lat_max = float(lat.min()), float(lat.max())
    xpad = max((lon_max - lon_min) * 0.04, 1e-4)
    ypad = max((lat_max - lat_min) * 0.04, 1e-4)
    plot_extent = [
        lon_min - xpad, lon_max + xpad,
        lat_min - ypad, lat_max + ypad,
    ]
    if basemap == "cartopy":
        ax.set_extent(plot_extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#dbeaf2", zorder=0)
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#ded8c8", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="#303030", linewidth=.7, zorder=1)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"), edgecolor="#666666", linewidth=.35, zorder=1)
    else:
        ax.set_xlim(plot_extent[0], plot_extent[1])
        ax.set_ylim(plot_extent[2], plot_extent[3])

    tile_basemaps = {"positron", "osm", "satellite"}
    if basemap in tile_basemaps:
        try:
            import contextily as ctx
        except ImportError as error:
            raise ImportError(
                "Tile basemaps require contextily. Install it with "
                "'conda install -c conda-forge contextily' or pip."
            ) from error
        providers = {
            "positron": ctx.providers.CartoDB.Positron,
            "osm": ctx.providers.OpenStreetMap.Mapnik,
            "satellite": ctx.providers.Esri.WorldImagery,
        }
        ctx.add_basemap(
            ax, source=providers[basemap], crs="EPSG:4326",
            reset_extent=True, attribution_size=6, zorder=0,
        )
    elif basemap == "roms":
        mask = wet_mask(ds)
        if mask is not None:
            land = xr.where(mask, np.nan, 1.0)
            ax.pcolormesh(
                lon, lat, land, shading="auto", cmap="Greys",
                vmin=0, vmax=1, zorder=0,
            )
    elif basemap not in (None, "cartopy"):
        raise ValueError(
            "basemap must be None, 'roms', 'cartopy', 'positron', 'osm', or 'satellite'"
        )

    first_speed = speed.isel({tname: 0})
    mesh = ax.pcolormesh(
        lon, lat, first_speed, shading="auto", cmap="magma",
        vmin=0, vmax=vmax, alpha=field_alpha, zorder=2,
    )
    fig.colorbar(mesh, ax=ax, pad=0.02, label=speed.attrs.get("units", "m s-1"))

    quiver = None
    sl = (slice(None, None, stride), slice(None, None, stride))
    if arrows:
        effective_scale = quiver_scale
        if effective_scale is None:
            effective_scale = vmax / 0.035
        quiver = ax.quiver(
            lon.values[sl], lat.values[sl],
            east.isel({tname: 0}).values[sl],
            north.isel({tname: 0}).values[sl],
            color="white", pivot="mid",
            angles="uv", scale_units="width", scale=effective_scale,
            width=quiver_width, headwidth=3.2, headlength=4.2,
            headaxislength=3.8, zorder=3,
        )

    ax.set(xlabel="Longitude", ylabel="Latitude")
    ax.set_aspect("equal", adjustable="box")
    title = ax.set_title("")

    def draw(frame_number):
        frame_speed = speed.isel({tname: frame_number})
        mesh.set_array(np.ma.masked_invalid(frame_speed.values).ravel())
        if quiver is not None:
            quiver.set_UVC(
                east.isel({tname: frame_number}).values[sl],
                north.isel({tname: frame_number}).values[sl],
            )
        timestamp = ds[tname].isel({tname: frame_indices[frame_number]}).values
        title.set_text(f"{level.title()} currents | {timestamp}")

    try:
        writer = FFMpegWriter(fps=fps, metadata={"artist": "ROMS analysis workspace"})
        target = output.with_suffix(".mp4")
        with writer.saving(fig, str(target), dpi):
            for frame_number in range(len(frame_indices)):
                draw(frame_number)
                writer.grab_frame()
    except (FileNotFoundError, RuntimeError):
        writer = PillowWriter(fps=fps)
        target = output.with_suffix(".gif")
        with writer.saving(fig, str(target), dpi):
            for frame_number in range(len(frame_indices)):
                draw(frame_number)
                writer.grab_frame()
    plt.close(fig)
    return target
