"""Small synthetic tests; no real ROMS file is required."""

import unittest

import numpy as np
import pandas as pd
import xarray as xr

import roms_tools as rt


def synthetic_dataset():
    nt, nz, eta, xi = 3, 2, 4, 3
    lon = np.tile(np.arange(xi, dtype=float), (eta, 1)) + 100
    lat = np.tile(np.arange(eta, dtype=float)[:, None], (1, xi)) + 5
    ds = xr.Dataset(
        data_vars={
            "lon_rho": (("eta_rho", "xi_rho"), lon),
            "lat_rho": (("eta_rho", "xi_rho"), lat),
            "lon_u": (("eta_u", "xi_u"), .5 * (lon[:, :-1] + lon[:, 1:])),
            "lat_u": (("eta_u", "xi_u"), .5 * (lat[:, :-1] + lat[:, 1:])),
            "lon_v": (("eta_v", "xi_v"), .5 * (lon[:-1] + lon[1:])),
            "lat_v": (("eta_v", "xi_v"), .5 * (lat[:-1] + lat[1:])),
            "mask_rho": (("eta_rho", "xi_rho"), np.ones((eta, xi))),
            "h": (("eta_rho", "xi_rho"), np.full((eta, xi), 20.0)),
            "angle": (("eta_rho", "xi_rho"), np.zeros((eta, xi))),
            "zeta": (("ocean_time", "eta_rho", "xi_rho"), np.zeros((nt, eta, xi))),
            "u": (("ocean_time", "s_rho", "eta_u", "xi_u"), np.ones((nt, nz, eta, xi - 1))),
            "v": (("ocean_time", "s_rho", "eta_v", "xi_v"), np.full((nt, nz, eta - 1, xi), 2.0)),
            "temp": (("ocean_time", "s_rho", "eta_rho", "xi_rho"), np.ones((nt, nz, eta, xi))),
            "Cs_r": (("s_rho",), np.array([-0.75, -0.25])),
            "hc": ((), 5.0),
            "Vtransform": ((), 2),
        },
        coords={
            "ocean_time": pd.date_range("2024-01-01", periods=nt, freq="h"),
            "s_rho": np.array([-0.75, -0.25]),
        },
    )
    return ds


class TestRomsTools(unittest.TestCase):
    def setUp(self):
        self.ds = synthetic_dataset()

    def test_currents_are_collocated(self):
        east, north, speed = rt.currents_at_rho(self.ds, 0, "surface")
        self.assertEqual(speed.shape, (4, 3))
        np.testing.assert_allclose(east, 1.0)
        np.testing.assert_allclose(north, 2.0)
        np.testing.assert_allclose(speed, np.sqrt(5))

    def test_vtransform_two_depth(self):
        indices = {"eta_rho": 0, "xi_rho": 0}
        z = rt.sigma_depth(self.ds, indices, 0)
        np.testing.assert_allclose(z, np.array([-15.0, -5.0]))

    def test_nearest_wet_cell(self):
        indices, lon, lat = rt.nearest_grid_cell(self.ds, 100.1, 5.1)
        self.assertEqual(indices, {"eta_rho": 0, "xi_rho": 0})
        self.assertEqual((lon, lat), (100.0, 5.0))


if __name__ == "__main__":
    unittest.main()

