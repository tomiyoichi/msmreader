# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""
MSMreader: 気象庁 GPV-MSM (GRIB2) データ判読・可視化・エリア抽出・フォーマット変換ツールキット
"""

from msmreader.reader import MSMDataset, MSMField
from msmreader.subset import extract_area, extract_point_timeseries
from msmreader.visualizer import plot_map, plot_meteogram
from msmreader.converter import to_netcdf, to_geotiff, to_csv, to_geojson_contours
from msmreader.metadata import PARAMETER_DEFINITIONS, AREA_PRESETS, MAJOR_CITIES

__version__ = "1.0.0"
__author__ = "TOMI Yoichi"
__license__ = "MIT"
__copyright__ = "Copyright (c) 2026 TOMI Yoichi"
__all__ = [
    "MSMDataset",
    "MSMField",
    "extract_area",
    "extract_point_timeseries",
    "plot_map",
    "plot_meteogram",
    "to_netcdf",
    "to_geotiff",
    "to_csv",
    "to_geojson_contours",
    "PARAMETER_DEFINITIONS",
    "AREA_PRESETS",
    "MAJOR_CITIES",
]
