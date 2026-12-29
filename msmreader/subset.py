# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""
Spatial subsetting and point extraction module for GPV-MSM data.
"""

from __future__ import annotations
import copy
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from msmreader.metadata import AREA_PRESETS, MAJOR_CITIES, PARAMETER_DEFINITIONS
from msmreader.reader import MSMDataset, MSMField


def extract_area(
    dataset: MSMDataset,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    area_name: Optional[str] = None,
) -> MSMDataset:
    """
    Crops the dataset to a specific geographic bounding box.

    Args:
        dataset: The input MSMDataset.
        bbox: Tuple of (lat_min, lat_max, lon_min, lon_max).
        area_name: Preset key in AREA_PRESETS (e.g., 'kanto', 'hokkaido', 'kinki').

    Returns:
        A new MSMDataset containing only the subsetted area.
    """
    if area_name:
        key = area_name.lower()
        if key in AREA_PRESETS:
            bbox = AREA_PRESETS[key]["bbox"]
        else:
            raise ValueError(f"Unknown area preset '{area_name}'. Choices: {list(AREA_PRESETS.keys())}")

    if bbox is None:
        return dataset

    lat_min, lat_max, lon_min, lon_max = bbox

    # MSM lats are typically in descending order: 47.6 -> 22.4
    lats = dataset.lats
    lons = dataset.lons

    lat_mask = (lats >= lat_min) & (lats <= lat_max)
    lon_mask = (lons >= lon_min) & (lons <= lon_max)

    lat_indices = np.where(lat_mask)[0]
    lon_indices = np.where(lon_mask)[0]

    if len(lat_indices) == 0 or len(lon_indices) == 0:
        raise ValueError(
            f"Specified bbox ({bbox}) does not overlap dataset coverage "
            f"(lat: {lats.min():.2f}~{lats.max():.2f}, lon: {lons.min():.2f}~{lons.max():.2f})"
        )

    lat_start, lat_end = lat_indices[0], lat_indices[-1] + 1
    lon_start, lon_end = lon_indices[0], lon_indices[-1] + 1

    sub_lats = lats[lat_start:lat_end]
    sub_lons = lons[lon_start:lon_end]

    # Create shallow clone of dataset structure
    subset_ds = copy.copy(dataset)
    subset_ds.lats = sub_lats
    subset_ds.lons = sub_lons
    subset_ds.fields = []

    for f in dataset.fields:
        sub_data = f.data[lat_start:lat_end, lon_start:lon_end]
        sub_field = MSMField(
            name=f.name,
            short_name=f.short_name,
            var_id=f.var_id,
            category=f.category,
            number=f.number,
            ref_time=f.ref_time,
            step=f.step,
            valid_time=f.valid_time,
            level_type=f.level_type,
            level=f.level,
            unit=f.unit,
            lats=sub_lats,
            lons=sub_lons,
            data=sub_data,
        )
        subset_ds.fields.append(sub_field)

    return subset_ds


def extract_point_timeseries(
    dataset: MSMDataset,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    city_name: Optional[str] = None,
    method: str = "nearest",  # 'nearest' or 'bilinear'
    level: Optional[int] = None,
) -> pd.DataFrame:
    """
    Extracts a time-series forecast DataFrame for a specific lat/lon coordinate or named city.

    Args:
        dataset: The input MSMDataset.
        lat: Latitude in degrees.
        lon: Longitude in degrees.
        city_name: Named city in MAJOR_CITIES (e.g. '東京', '大阪', '札幌').
        method: Interpolation method ('nearest' or 'bilinear').
        level: Vertical level (hPa) for upper data (defaults to 1000hPa or surface).

    Returns:
        pd.DataFrame indexed by valid_time with columns for each parameter.
    """
    if city_name:
        if city_name in MAJOR_CITIES:
            lat, lon = MAJOR_CITIES[city_name]
        else:
            raise ValueError(f"Unknown city '{city_name}'. Choices: {list(MAJOR_CITIES.keys())}")

    if lat is None or lon is None:
        raise ValueError("Either lat/lon or city_name must be provided.")

    lats = dataset.lats
    lons = dataset.lons

    # Check bounds
    if not (lats.min() <= lat <= lats.max() and lons.min() <= lon <= lons.max()):
        raise ValueError(
            f"Point ({lat}, {lon}) is out of dataset bounds "
            f"[{lats.min():.2f}, {lats.max():.2f}] x [{lons.min():.2f}, {lons.max():.2f}]"
        )

    # Prepare interpolation coordinates
    # Note: RegularGridInterpolator expects strictly increasing coordinate arrays
    lat_is_descending = lats[0] > lats[-1]
    if lat_is_descending:
        lat_arr = lats[::-1]
    else:
        lat_arr = lats
    lon_arr = lons

    steps = dataset.steps
    times = []
    records = []

    # Choose target level if upper
    if dataset.is_upper and level is None:
        level = 1000 if 1000 in dataset.levels else dataset.levels[0]

    for step in steps:
        step_fields = [
            f for f in dataset.fields
            if f.step == step and (level is None or f.level == level)
        ]
        if not step_fields:
            continue

        valid_time = step_fields[0].valid_time
        record = {
            "step": step,
            "valid_time": valid_time,
            "target_lat": lat,
            "target_lon": lon,
        }

        for f in step_fields:
            data_grid = f.display_data
            if lat_is_descending:
                grid = data_grid[::-1, :]
            else:
                grid = data_grid

            if method == "nearest":
                # Find closest index
                i_lat = np.argmin(np.abs(lats - lat))
                i_lon = np.argmin(np.abs(lons - lon))
                val = float(data_grid[i_lat, i_lon])
            else:
                # Bilinear interpolation
                interp = RegularGridInterpolator(
                    (lat_arr, lon_arr),
                    grid,
                    method="linear",
                    bounds_error=False,
                    fill_value=np.nan,
                )
                val = float(interp([lat, lon])[0])

            record[f.var_id] = round(val, 2)
            # Add Japanese labeled column as well
            record[f"{f.name_ja} ({f.display_unit})"] = round(val, 2)

        # Compute synthetic wind if u and v exist
        u_key = "10u" if "10u" in record else ("u" if "u" in record else None)
        v_key = "10v" if "10v" in record else ("v" if "v" in record else None)
        if u_key and v_key and u_key in record and v_key in record:
            u_val = record[u_key]
            v_val = record[v_key]
            spd = np.sqrt(u_val**2 + v_val**2)
            deg = (270 - np.rad2deg(np.arctan2(v_val, u_val))) % 360
            record["wind_speed"] = round(spd, 2)
            record["wind_dir_deg"] = round(deg, 1)
            record["風速 (m/s)"] = round(spd, 2)
            record["風向 (度)"] = round(deg, 1)

        records.append(record)

    df = pd.DataFrame(records)
    if not df.empty:
        df.set_index("valid_time", inplace=True)
    return df
