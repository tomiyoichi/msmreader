# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""
FastAPI application for interactive MSM Web Dashboard.
"""

from __future__ import annotations
import os
import io
from typing import Optional
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from msmreader.reader import MSMDataset
from msmreader.subset import extract_area, extract_point_timeseries
from msmreader.visualizer import plot_map, plot_meteogram
from msmreader.converter import to_netcdf, to_geotiff, to_csv
from msmreader.metadata import AREA_PRESETS, MAJOR_CITIES, PARAMETER_DEFINITIONS

app = FastAPI(title="MSM Reader & Visualizer Web Dashboard")

# Global loaded dataset instance
current_dataset: Optional[MSMDataset] = None

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    html_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(html_file):
        with open(html_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>MSM Dashboard frontend loading...</h1>"


@app.get("/api/info")
def get_info():
    global current_dataset
    if current_dataset is None:
        return {"loaded": False}
    summary = current_dataset.summary()
    summary["loaded"] = True
    summary["presets"] = list(AREA_PRESETS.keys())
    summary["cities"] = list(MAJOR_CITIES.keys())
    return summary


@app.post("/api/load_sample")
def load_sample(sample_type: str = Query("surf")):
    global current_dataset
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if sample_type == "upper":
        fname = "sample_msm_upper.bin"
    else:
        fname = "sample_msm_surf.bin"

    fpath = os.path.join(base_dir, fname)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail=f"Sample file {fname} not found.")

    current_dataset = MSMDataset(fpath)
    return get_info()


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    global current_dataset
    temp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "uploads"))
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, file.filename)

    with open(temp_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        current_dataset = MSMDataset(temp_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse GRIB2 file: {str(e)}")

    return get_info()


@app.get("/api/map_image")
def get_map_image(
    var_id: str = "t",
    step: int = 0,
    level: Optional[int] = None,
    area: Optional[str] = None,
    wind: bool = True,
    prmsl: bool = True,
):
    global current_dataset
    if current_dataset is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    ds = current_dataset
    if area and area in AREA_PRESETS:
        ds = extract_area(ds, area_name=area)

    fig = plot_map(
        dataset=ds,
        var_id=var_id,
        step=step,
        level=level,
        overlay_wind=wind,
        overlay_prmsl=prmsl,
        figsize=(10, 8),
        dpi=130,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")


@app.get("/api/meteogram_image")
def get_meteogram_image(
    city: Optional[str] = "東京",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
):
    global current_dataset
    if current_dataset is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    fig = plot_meteogram(
        dataset=current_dataset,
        city_name=city if city else None,
        lat=lat,
        lon=lon,
        figsize=(11, 8.5),
        dpi=130,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")


@app.get("/api/timeseries")
def get_timeseries_data(
    city: Optional[str] = "東京",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
):
    global current_dataset
    if current_dataset is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    df = extract_point_timeseries(current_dataset, lat=lat, lon=lon, city_name=city)
    df_reset = df.reset_index()
    # Format valid_time string
    df_reset["valid_time_str"] = df_reset["valid_time"].dt.strftime("%m/%d %H:00 UTC")
    # Replace NaN with None for valid JSON serialization
    df_reset = df_reset.replace({np.nan: None})
    return df_reset.to_dict(orient="records")


@app.get("/api/download")
def download_data(
    format: str,
    var_id: Optional[str] = "t",
    step: int = 0,
    area: Optional[str] = None,
    city: Optional[str] = "東京",
):
    global current_dataset
    if current_dataset is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    ds = current_dataset
    if area and area in AREA_PRESETS:
        ds = extract_area(ds, area_name=area)

    temp_export = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "exports"))
    os.makedirs(temp_export, exist_ok=True)

    fmt = format.lower()
    if fmt == "netcdf":
        out_name = f"msm_{area or 'all'}_{ds.ref_time.strftime('%Y%m%d%H')}.nc"
        out_path = os.path.join(temp_export, out_name)
        to_netcdf(ds, out_path)
        media_type = "application/x-netcdf"
    elif fmt == "geotiff":
        out_name = f"msm_{var_id}_step{step}_{area or 'all'}.tif"
        out_path = os.path.join(temp_export, out_name)
        to_geotiff(ds, out_path, var_id=var_id, step=step)
        media_type = "image/tiff"
    elif fmt == "csv":
        out_name = f"msm_{city or 'point'}_forecast.csv"
        out_path = os.path.join(temp_export, out_name)
        to_csv(ds, out_path, mode="point", city_name=city)
        media_type = "text/csv"
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported format {format}")

    def file_stream():
        with open(out_path, "rb") as f:
            while chunk := f.read(65536):
                yield chunk

    return StreamingResponse(
        file_stream(),
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename={out_name}"},
    )


def run_server(host: str = "127.0.0.1", port: int = 8000, default_file: Optional[str] = None):
    import uvicorn
    global current_dataset
    if default_file and os.path.exists(default_file):
        current_dataset = MSMDataset(default_file)
    else:
        # Load surface sample by default if available
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        sfc_sample = os.path.join(base_dir, "sample_msm_surf.bin")
        if os.path.exists(sfc_sample):
            current_dataset = MSMDataset(sfc_sample)

    print(f"\n=======================================================")
    print(f"🚀 GPV-MSM Web Dashboard 起動完了!")
    print(f"🌐 ブラウザでアクセスしてください: http://{host}:{port}")
    print(f"=======================================================\n")
    uvicorn.run(app, host=host, port=port)
