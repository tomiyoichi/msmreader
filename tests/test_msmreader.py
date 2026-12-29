# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""
Test suite for msmreader package.
"""

import os
import unittest
import numpy as np
import pandas as pd

from msmreader.reader import MSMDataset
from msmreader.subset import extract_area, extract_point_timeseries
from msmreader.visualizer import plot_map, plot_meteogram
from msmreader.converter import to_netcdf, to_geotiff, to_csv, to_geojson_contours
from msmreader.metadata import AREA_PRESETS, MAJOR_CITIES

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SURF_SAMPLE = os.path.join(BASE_DIR, "sample_msm_surf.bin")
UPPER_SAMPLE = os.path.join(BASE_DIR, "sample_msm_upper.bin")


class TestMSMReader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ds_surf = MSMDataset(SURF_SAMPLE)
        cls.ds_upper = MSMDataset(UPPER_SAMPLE)

    def test_surface_dataset(self):
        self.assertFalse(self.ds_surf.is_upper)
        self.assertEqual(len(self.ds_surf.steps), 16)
        self.assertIn("t", self.ds_surf.variables)
        self.assertIn("prmsl", self.ds_surf.variables)
        self.assertIn("10u", self.ds_surf.variables)
        self.assertIn("10v", self.ds_surf.variables)
        self.assertIn("apcp", self.ds_surf.variables)

        # Check field retrieval
        f_temp = self.ds_surf.get_field("t", step=0)
        self.assertIsNotNone(f_temp)
        self.assertEqual(f_temp.data.shape, (505, 481))
        # Temperature in degC should be reasonable (-50 to +50 degC)
        display_t = f_temp.display_data
        self.assertTrue(-50 < display_t.mean() < 50)

    def test_upper_dataset(self):
        self.assertTrue(self.ds_upper.is_upper)
        self.assertIn(850, self.ds_upper.levels)
        self.assertIn(500, self.ds_upper.levels)
        self.assertIn("gh", self.ds_upper.variables)
        self.assertIn("u", self.ds_upper.variables)
        self.assertIn("v", self.ds_upper.variables)

        f_gh = self.ds_upper.get_field("gh", step=0, level=500)
        self.assertIsNotNone(f_gh)
        self.assertEqual(f_gh.data.shape, (253, 241))
        # 500 hPa geopotential height is typically ~5000-6000m
        self.assertTrue(4800 < f_gh.data.mean() < 6000)

    def test_area_extraction(self):
        sub_kanto = extract_area(self.ds_surf, area_name="kanto")
        self.assertLess(len(sub_kanto.lats), len(self.ds_surf.lats))
        self.assertLess(len(sub_kanto.lons), len(self.ds_surf.lons))
        self.assertTrue(sub_kanto.lats.min() >= AREA_PRESETS["kanto"]["bbox"][0])
        self.assertTrue(sub_kanto.lats.max() <= AREA_PRESETS["kanto"]["bbox"][1])

    def test_point_timeseries(self):
        df_tokyo = extract_point_timeseries(self.ds_surf, city_name="東京")
        self.assertEqual(len(df_tokyo), 16)
        self.assertIn("t", df_tokyo.columns)
        self.assertIn("prmsl", df_tokyo.columns)
        self.assertIn("wind_speed", df_tokyo.columns)
        self.assertIn("wind_dir_deg", df_tokyo.columns)

    def test_converters(self):
        test_dir = os.path.join(BASE_DIR, "scratch_test")
        os.makedirs(test_dir, exist_ok=True)

        # NetCDF
        nc_out = os.path.join(test_dir, "test.nc")
        sub_ds = extract_area(self.ds_surf, area_name="kanto")
        to_netcdf(sub_ds, nc_out)
        self.assertTrue(os.path.exists(nc_out))
        self.assertGreater(os.path.getsize(nc_out), 1000)

        # GeoTIFF
        tif_out = os.path.join(test_dir, "test.tif")
        to_geotiff(sub_ds, tif_out, var_id="t", step=0)
        self.assertTrue(os.path.exists(tif_out))
        self.assertGreater(os.path.getsize(tif_out), 1000)

        # CSV
        csv_out = os.path.join(test_dir, "test.csv")
        to_csv(self.ds_surf, csv_out, mode="point", city_name="東京")
        self.assertTrue(os.path.exists(csv_out))
        self.assertGreater(os.path.getsize(csv_out), 500)

        # GeoJSON
        gj_out = os.path.join(test_dir, "test.geojson")
        to_geojson_contours(sub_ds, gj_out, var_id="t", step=0, levels=5)
        self.assertTrue(os.path.exists(gj_out))
        self.assertGreater(os.path.getsize(gj_out), 500)

        # Clean up
        import shutil
        shutil.rmtree(test_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
