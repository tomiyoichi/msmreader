# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""
GRIB2 parser and dataset model for JMA GPV-MSM data.
"""

from __future__ import annotations
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import eccodes

from msmreader.metadata import PARAMETER_DEFINITIONS, GRIB2_PARAM_MAP


class MSMField:
    """Represents a single 2D meteorological field at a specific time and level."""

    def __init__(
        self,
        name: str,
        short_name: str,
        var_id: str,
        category: int,
        number: int,
        ref_time: datetime,
        step: int,
        valid_time: datetime,
        level_type: str,
        level: int,
        unit: str,
        lats: np.ndarray,
        lons: np.ndarray,
        data: np.ndarray,
    ):
        self.name = name
        self.short_name = short_name
        self.var_id = var_id  # e.g. 't', 'prmsl', '10u', 'apcp'
        self.category = category
        self.number = number
        self.ref_time = ref_time
        self.step = step  # Forecast hour
        self.valid_time = valid_time
        self.level_type = level_type
        self.level = level
        self.unit = unit
        self.lats = lats  # shape (Nj,)
        self.lons = lons  # shape (Ni,)
        self.data = data  # shape (Nj, Ni)

    @property
    def display_data(self) -> np.ndarray:
        """Returns data scaled and offset for display (e.g., K -> degC, Pa -> hPa)."""
        param_def = PARAMETER_DEFINITIONS.get(self.var_id)
        if param_def:
            scale = param_def.get("scale", 1.0)
            offset = param_def.get("offset", 0.0)
            return self.data * scale + offset
        return self.data

    @property
    def display_unit(self) -> str:
        param_def = PARAMETER_DEFINITIONS.get(self.var_id)
        if param_def:
            return param_def.get("unit_display", self.unit)
        return self.unit

    @property
    def name_ja(self) -> str:
        param_def = PARAMETER_DEFINITIONS.get(self.var_id)
        if param_def:
            return param_def.get("name_ja", self.name)
        return self.name

    def __repr__(self) -> str:
        return (
            f"<MSMField: {self.var_id} ({self.name_ja}) "
            f"step={self.step}h level={self.level} shape={self.data.shape}>"
        )


class MSMDataset:
    """
    Container for all fields decoded from a GPV-MSM GRIB2 file.
    """

    def __init__(self, filepath: str):
        self.filepath = os.path.abspath(filepath)
        self.filename = os.path.basename(filepath)
        self.fields: List[MSMField] = []
        self.is_upper: bool = False
        self.ref_time: Optional[datetime] = None
        self.lats: Optional[np.ndarray] = None
        self.lons: Optional[np.ndarray] = None
        self._load()

    def _load(self):
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")

        eccodes.codes_grib_multi_support_on()

        with open(self.filepath, "rb") as f:
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break

                try:
                    cat = eccodes.codes_get(gid, "parameterCategory")
                    num = eccodes.codes_get(gid, "parameterNumber")
                    short_name = eccodes.codes_get(gid, "shortName")
                    name = eccodes.codes_get(gid, "name")
                    unit = eccodes.codes_get(gid, "units")
                    level_type = eccodes.codes_get(gid, "typeOfLevel")
                    level = eccodes.codes_get(gid, "level")
                    step = eccodes.codes_get(gid, "step")
                    data_date = eccodes.codes_get(gid, "dataDate")
                    data_time = eccodes.codes_get(gid, "dataTime")

                    # Grid info
                    ni = eccodes.codes_get(gid, "Ni")
                    nj = eccodes.codes_get(gid, "Nj")
                    lat_first = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                    lat_last = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
                    lon_first = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                    lon_last = eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees")

                    # Coordinates
                    lats = np.linspace(lat_first, lat_last, nj)
                    lons = np.linspace(lon_first, lon_last, ni)

                    # Values
                    vals = eccodes.codes_get_values(gid).reshape((nj, ni))

                    # Parse datetime
                    # dataDate: YYYYMMDD, dataTime: HHMM (e.g., 0, 300, 1200)
                    dt_str = f"{data_date:08d}{data_time:04d}"
                    ref_dt = datetime.strptime(dt_str, "%Y%m%d%H%M")
                    valid_dt = ref_dt + timedelta(hours=step)

                    if self.ref_time is None:
                        self.ref_time = ref_dt
                    if self.lats is None:
                        self.lats = lats
                        self.lons = lons

                    # Identify internal variable key
                    var_id = GRIB2_PARAM_MAP.get((cat, num), short_name.lower())
                    if level_type == "isobaricInhPa":
                        self.is_upper = True
                        if var_id == "10u":
                            var_id = "u"
                        elif var_id == "10v":
                            var_id = "v"

                    field = MSMField(
                        name=name,
                        short_name=short_name,
                        var_id=var_id,
                        category=cat,
                        number=num,
                        ref_time=ref_dt,
                        step=step,
                        valid_time=valid_dt,
                        level_type=level_type,
                        level=level,
                        unit=unit,
                        lats=lats,
                        lons=lons,
                        data=vals,
                    )
                    self.fields.append(field)

                finally:
                    eccodes.codes_release(gid)

    @property
    def steps(self) -> List[int]:
        """All unique forecast steps (hours)."""
        return sorted(list(set(f.step for f in self.fields)))

    @property
    def levels(self) -> List[int]:
        """All unique vertical levels (hPa or 0)."""
        return sorted(list(set(f.level for f in self.fields)))

    @property
    def variables(self) -> List[str]:
        """All unique variable IDs available."""
        return sorted(list(set(f.var_id for f in self.fields)))

    def get_field(
        self,
        var_id: str,
        step: int = 0,
        level: Optional[int] = None,
    ) -> Optional[MSMField]:
        """
        Retrieve a specific field by variable ID, forecast step, and optional level.
        """
        for f in self.fields:
            if f.var_id == var_id and f.step == step:
                if level is None or f.level == level:
                    return f
        return None

    def get_wind(
        self,
        step: int = 0,
        level: Optional[int] = None,
    ) -> Optional[Tuple[MSMField, MSMField, np.ndarray, np.ndarray]]:
        """
        Returns (u_field, v_field, wind_speed, wind_direction_deg).
        Direction is standard meteorological direction (where the wind comes from, 0=North, 90=East, etc.).
        """
        u_var = "u" if self.is_upper else "10u"
        v_var = "v" if self.is_upper else "10v"
        f_u = self.get_field(u_var, step=step, level=level)
        f_v = self.get_field(v_var, step=step, level=level)
        if f_u is None or f_v is None:
            return None

        u_data = f_u.data
        v_data = f_v.data
        speed = np.sqrt(u_data**2 + v_data**2)
        # Wind direction: from which the wind blows (0=N, 90=E, 180=S, 270=W)
        direction = (270 - np.rad2deg(np.arctan2(v_data, u_data))) % 360

        return f_u, f_v, speed, direction

    def summary(self) -> Dict[str, Any]:
        """Returns structured metadata dictionary for the dataset."""
        var_summaries = []
        for v in self.variables:
            sample_f = next((f for f in self.fields if f.var_id == v), None)
            var_summaries.append({
                "var_id": v,
                "name_ja": sample_f.name_ja if sample_f else v,
                "name_en": sample_f.name if sample_f else v,
                "unit": sample_f.display_unit if sample_f else "",
                "level_type": sample_f.level_type if sample_f else "",
            })

        return {
            "filename": self.filename,
            "filepath": self.filepath,
            "is_upper": self.is_upper,
            "type_label": "気圧面データ (Upper Level)" if self.is_upper else "地上データ (Surface)",
            "ref_time": self.ref_time.strftime("%Y-%m-%d %H:%M:%S UTC") if self.ref_time else None,
            "steps": self.steps,
            "levels": self.levels if self.is_upper else [0],
            "grid": {
                "ni": len(self.lons) if self.lons is not None else 0,
                "nj": len(self.lats) if self.lats is not None else 0,
                "lat_min": float(self.lats.min()) if self.lats is not None else None,
                "lat_max": float(self.lats.max()) if self.lats is not None else None,
                "lon_min": float(self.lons.min()) if self.lons is not None else None,
                "lon_max": float(self.lons.max()) if self.lons is not None else None,
                "dlat": float(abs(self.lats[1] - self.lats[0])) if self.lats is not None and len(self.lats) > 1 else None,
                "dlon": float(abs(self.lons[1] - self.lons[0])) if self.lons is not None and len(self.lons) > 1 else None,
            },
            "total_fields": len(self.fields),
            "variables": var_summaries,
        }

    def to_xarray(self) -> Any:
        """
        Converts the dataset to an xarray.Dataset.
        """
        import xarray as xr
        import pandas as pd

        valid_times = sorted(list(set(f.valid_time for f in self.fields)))
        lats = self.lats
        lons = self.lons

        if self.is_upper:
            levels = self.levels
            coords = {
                "time": valid_times,
                "level": levels,
                "lat": lats,
                "lon": lons,
            }
            data_vars = {}
            for v in self.variables:
                arr = np.full((len(valid_times), len(levels), len(lats), len(lons)), np.nan, dtype=np.float32)
                for f in self.fields:
                    if f.var_id == v:
                        t_idx = valid_times.index(f.valid_time)
                        l_idx = levels.index(f.level)
                        arr[t_idx, l_idx, :, :] = f.data
                data_vars[v] = (["time", "level", "lat", "lon"], arr, {"units": f.unit, "long_name": f.name_ja})
        else:
            coords = {
                "time": valid_times,
                "lat": lats,
                "lon": lons,
            }
            data_vars = {}
            for v in self.variables:
                arr = np.full((len(valid_times), len(lats), len(lons)), np.nan, dtype=np.float32)
                for f in self.fields:
                    if f.var_id == v:
                        t_idx = valid_times.index(f.valid_time)
                        arr[t_idx, :, :] = f.data
                data_vars[v] = (["time", "lat", "lon"], arr, {"units": f.unit, "long_name": f.name_ja})

        attrs = {
            "title": f"JMA GPV-MSM Data ({'Upper' if self.is_upper else 'Surface'})",
            "reference_time": str(self.ref_time),
            "source_file": self.filename,
        }
        return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)
