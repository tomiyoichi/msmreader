# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""
Format conversion engine for GPV-MSM meteorological data.
Supports NetCDF4 (.nc), GeoTIFF (.tif), CSV (.csv), and GeoJSON (.geojson).
"""

from __future__ import annotations
import os
import json
from typing import Optional, List, Union
import numpy as np
import pandas as pd

from msmreader.reader import MSMDataset, MSMField
from msmreader.subset import extract_point_timeseries


def to_netcdf(
    dataset: MSMDataset,
    output_path: str,
    compression_level: int = 4,
) -> str:
    """
    Exports the dataset to CF-compliant NetCDF4 format (.nc).

    Args:
        dataset: The MSMDataset.
        output_path: Output .nc file path.
        compression_level: zlib compression level (0-9).

    Returns:
        Absolute path to the created file.
    """
    xr_ds = dataset.to_xarray()
    encoding = {}
    for var in xr_ds.data_vars:
        encoding[var] = {"zlib": True, "complevel": compression_level}

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    xr_ds.to_netcdf(output_path, encoding=encoding, engine="netcdf4")
    return os.path.abspath(output_path)


def to_geotiff(
    dataset: MSMDataset,
    output_path: str,
    var_id: str = "t",
    step: int = 0,
    level: Optional[int] = None,
) -> str:
    """
    Exports a 2D meteorological field to GeoTIFF (.tif) with EPSG:4326 WGS84 CRS.

    Args:
        dataset: The MSMDataset.
        output_path: Destination .tif file path.
        var_id: Variable identifier ('t', 'prmsl', 'apcp', etc.).
        step: Forecast step hour.
        level: Pressure level (hPa) for upper data.

    Returns:
        Absolute path to the created file.
    """
    import rasterio
    from rasterio.transform import from_origin

    field = dataset.get_field(var_id, step=step, level=level)
    if field is None:
        raise ValueError(f"Variable '{var_id}' not found for step={step}, level={level}")

    data = field.display_data.astype(np.float32)
    lats = dataset.lats
    lons = dataset.lons

    # Grid bounds and pixel resolutions
    # MSM starts from top-left: lat_max (North) and lon_min (West)
    north = float(max(lats[0], lats[-1]))
    west = float(min(lons[0], lons[-1]))
    dlat = float(abs(lats[1] - lats[0]))
    dlon = float(abs(lons[1] - lons[0]))

    # If latitudes are ascending, flip array so row 0 is North
    if lats[0] < lats[-1]:
        data = np.flipud(data)

    height, width = data.shape
    transform = from_origin(west - dlon / 2.0, north + dlat / 2.0, dlon, dlat)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(data, 1)
        dst.set_band_description(1, f"{field.name_ja} [{field.display_unit}]")
        dst.update_tags(
            VARIABLE=var_id,
            NAME_JA=field.name_ja,
            UNIT=field.display_unit,
            STEP_HOUR=str(step),
            VALID_TIME=field.valid_time.isoformat(),
            REF_TIME=dataset.ref_time.isoformat() if dataset.ref_time else "",
        )

    return os.path.abspath(output_path)


def to_csv(
    dataset: MSMDataset,
    output_path: str,
    mode: str = "point",  # 'point' or 'grid'
    var_id: Optional[str] = None,
    step: int = 0,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    city_name: Optional[str] = "東京",
) -> str:
    """
    Exports data to CSV format.

    Args:
        dataset: The MSMDataset.
        output_path: Destination .csv file path.
        mode:
            - 'point': Timeseries forecast table for a specific point / city.
            - 'grid': Spatial 2D table (lat, lon, values) for a specific step.
        var_id: Target variable for 'grid' mode (e.g. 't', 'prmsl').
        step: Forecast step for 'grid' mode.
        lat, lon: Coordinate for 'point' mode.
        city_name: Named city for 'point' mode.

    Returns:
        Absolute path to the created CSV.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    if mode == "point":
        df = extract_point_timeseries(dataset, lat=lat, lon=lon, city_name=city_name)
        df.to_csv(output_path, encoding="utf-8-sig")
    elif mode == "grid":
        lons = dataset.lons
        lats = dataset.lats
        LON, LAT = np.meshgrid(lons, lats)

        data_dict = {
            "lat": LAT.flatten(),
            "lon": LON.flatten(),
        }

        # If specific variable requested, only export that; otherwise all variables at this step
        vars_to_export = [var_id] if var_id else dataset.variables
        for v in vars_to_export:
            f = dataset.get_field(v, step=step)
            if f is not None:
                data_dict[f"{v}_{f.display_unit}"] = f.display_data.flatten()

        df = pd.DataFrame(data_dict)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choices: 'point', 'grid'")

    return os.path.abspath(output_path)


def to_geojson_contours(
    dataset: MSMDataset,
    output_path: str,
    var_id: str = "t",
    step: int = 0,
    levels: Union[int, List[float]] = 10,
) -> str:
    """
    Generates contour lines as GeoJSON LineStrings for web mapping (Leaflet/Mapbox).
    """
    import matplotlib.pyplot as plt
    from shapely.geometry import LineString, mapping

    field = dataset.get_field(var_id, step=step)
    if field is None:
        raise ValueError(f"Variable '{var_id}' not found for step={step}")

    lons = dataset.lons
    lats = dataset.lats
    LON, LAT = np.meshgrid(lons, lats)
    data = field.display_data

    # Use matplotlib contour engine without drawing on screen
    fig, ax = plt.subplots()
    cs = ax.contour(LON, LAT, data, levels=levels)
    plt.close(fig)

    features = []
    # Iterate through contour levels and line segments
    if hasattr(cs, "allsegs"):
        for level_val, segs in zip(cs.levels, cs.allsegs):
            for seg in segs:
                if len(seg) >= 2:
                    line_geom = LineString([(float(pt[0]), float(pt[1])) for pt in seg])
                    features.append({
                        "type": "Feature",
                        "geometry": mapping(line_geom),
                        "properties": {
                            "value": round(float(level_val), 2),
                            "variable": var_id,
                            "unit": field.display_unit,
                            "name_ja": field.name_ja,
                            "step": step,
                        },
                    })
    elif hasattr(cs, "collections"):
        for level_val, line_coll in zip(cs.levels, cs.collections):
            for p in line_coll.get_paths():
                v = p.vertices
                if len(v) >= 2:
                    line_geom = LineString([(float(pt[0]), float(pt[1])) for pt in v])
                    features.append({
                        "type": "Feature",
                        "geometry": mapping(line_geom),
                        "properties": {
                            "value": round(float(level_val), 2),
                            "variable": var_id,
                            "unit": field.display_unit,
                            "name_ja": field.name_ja,
                            "step": step,
                        },
                    })

    geojson_doc = {
        "type": "FeatureCollection",
        "features": features,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(geojson_doc, f, ensure_ascii=False)

    return os.path.abspath(output_path)
