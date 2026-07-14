# Penang ROMS analysis workspace

This workspace analyses `roms_penang_his.nc`: a 3-D ROMS history file with 742 times, 15 `s_rho` layers, a 40×20 rho grid, staggered u/v grids, HYCOM initial/open-boundary fields, and MERRA atmospheric forcing.

The global title still says `UPWELLING` because that application header was retained. Interpret the run as realistic-forced only after checking forcing quality, boundary coverage, tides, rivers, spin-up, and validation against observations.

## Directory layout

```text
roms_analysis_workspace/
├── config.py                 # paths, station, time and plotting choices
├── roms_tools.py             # reusable ROMS calculations and plots
├── run_analysis.py           # optional non-notebook batch run
├── requirements.txt
├── environment.yml
├── data/                     # put roms_penang_his.nc here
├── derived/                  # generated CSV tables
├── figures/                  # generated PNG/MP4/GIF files
└── notebooks/
    ├── 01_Dataset_Overview.ipynb
    ├── 02_Bathymetry.ipynb
    ├── 03_Surface_Maps.ipynb
    ├── 04_Current_Analysis.ipynb
    ├── 05_Time_Series.ipynb
    ├── 06_Vertical_Profiles.ipynb
    ├── 07_Hovmoller.ipynb
    ├── 08_Statistics.ipynb
    └── 09_Animation.ipynb
```

## 1. Copy or link the NetCDF file

From this workspace directory:

```bash
cp /path/to/roms_penang_his.nc data/roms_penang_his.nc
```

For a large file, a symbolic link avoids a duplicate copy:

```bash
ln -s /absolute/path/to/roms_penang_his.nc data/roms_penang_his.nc
```

Alternatively set `DATA_FILE` to its absolute path in `config.py`.

## 2A. Use the existing `wrf_env4` environment

```bash
conda activate wrf_env4
conda install -c conda-forge xarray netcdf4 h5netcdf pandas matplotlib pillow ipykernel jupyterlab ffmpeg
python -m ipykernel install --user --name wrf_env4 --display-name "Python (wrf_env4)"
```

Restart Jupyter after registering the kernel. In each notebook select **Python (wrf_env4)**.

## 2B. Or create a clean environment

```bash
conda env create -f environment.yml
conda activate roms_analysis
python -m ipykernel install --user --name roms_analysis --display-name "Python (ROMS Analysis)"
```

If using pip instead:

```bash
python -m pip install -r requirements.txt
```

## 3. Edit the configuration

Open `config.py` and verify:

- `DATA_FILE`
- `STATION_LON`, `STATION_LAT`, and `STATION_NAME`
- `MAP_TIME_INDEX`
- animation step and FPS

The default point is 100.3288°E, 5.4141°N near George Town. Extraction always chooses the nearest **wet** native-grid cell.

## 4. Launch and run in order

```bash
jupyter lab
```

Open `notebooks/01_Dataset_Overview.ipynb`, then work through notebooks 02–09. Restarting the kernel between notebooks is optional but frees memory. Every notebook closes the dataset in its last cell.

For an essential headless batch run instead:

```bash
python run_analysis.py
```

Run the synthetic staggered-grid and depth tests with:

```bash
python -m unittest tests/test_roms_tools.py
```

## Scientific details handled by the code

- `temp`, `salt`, `rho`, `zeta`, and `h` use rho cells.
- `u` and `v` are interpolated from staggered faces to rho cells.
- When `angle` is present, grid-aligned velocity is rotated to east/north.
- Land cells are masked where `mask_*` variables exist.
- Surface is `s_rho=-1`; bottom is `s_rho=0` for the supplied coordinate ordering.
- Profiles and Hovmöller plots use physical depth in metres for ROMS `Vtransform=1` or `2`.
- Animation uses fixed color limits and falls back from MP4 to GIF if ffmpeg is unavailable.

## Interpretation cautions

1. Check that all 31 HYCOM boundary/climatology files fully cover the simulation period.
2. Confirm whether tidal constituents were supplied; HYCOM sea level alone may not reproduce Penang tides adequately.
3. Confirm whether rivers/freshwater discharge are included—important for coastal salinity.
4. Treat the first part of the run as spin-up unless a validated restart was used.
5. `rho` is commonly a density anomaly; inspect `ds['rho'].attrs` before adding 1000 kg m⁻³.
6. Validate SST, sea level, salinity, and currents against independent observations before scientific conclusions.

## Regenerate notebooks

The notebooks are generated from readable cells in `build_notebooks.py`:

```bash
python build_notebooks.py
```
