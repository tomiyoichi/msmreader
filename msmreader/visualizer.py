# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""
Visualization engine for GPV-MSM meteorological data using Matplotlib.
Supports overlaying Japanese prefecture boundaries, pressure contours, wind vectors, and meteograms.
"""

from __future__ import annotations
import os
import json
from typing import Optional, Tuple, Union, List
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend suitable for server and CLI
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
import pandas as pd

from msmreader.metadata import PARAMETER_DEFINITIONS
from msmreader.reader import MSMDataset, MSMField
from msmreader.subset import extract_point_timeseries

# Configure Japanese font support for Windows / Linux / macOS
import matplotlib.font_manager as fm
_preferred_fonts = ["Meiryo", "Yu Gothic", "MS Gothic", "Noto Sans CJK JP", "Takao", "IPAexGothic"]
_installed_fonts = {f.name for f in fm.fontManager.ttflist}
for _f in _preferred_fonts:
    if _f in _installed_fonts:
        plt.rcParams["font.sans-serif"] = [_f] + plt.rcParams["font.sans-serif"]
        break
plt.rcParams["axes.unicode_minus"] = False

# Path to bundled prefecture GeoJSON
GEOJSON_PATH = os.path.join(os.path.dirname(__file__), "data", "japan_pref.geojson")

# Custom JMA-style precipitation colormap
RAIN_COLORS = [
    (1.0, 1.0, 1.0, 0.0),   # 0: Transparent
    (0.65, 0.85, 1.0, 0.9), # 1-5 mm: Light blue
    (0.20, 0.60, 1.0, 0.9), # 5-10 mm: Blue
    (0.00, 0.30, 0.9, 0.9), # 10-20 mm: Dark blue
    (1.00, 0.90, 0.0, 0.95),# 20-30 mm: Yellow
    (1.00, 0.50, 0.0, 0.95),# 30-50 mm: Orange
    (0.95, 0.10, 0.1, 0.95),# 50-80 mm: Red
    (0.70, 0.00, 0.7, 0.95),# 80+ mm: Purple
]
RAIN_LEVELS = [0, 1, 5, 10, 20, 30, 50, 80, 150]


def _draw_boundaries(ax, bbox=None):
    """Draws Japanese prefecture boundaries and coastline from GeoJSON."""
    if not os.path.exists(GEOJSON_PATH):
        return

    try:
        from shapely.geometry import shape
        with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        for feat in data.get("features", []):
            geom = shape(feat["geometry"])
            if geom.geom_type == "Polygon":
                geoms = [geom]
            elif geom.geom_type == "MultiPolygon":
                geoms = geom.geoms
            else:
                continue

            for p in geoms:
                x, y = p.exterior.xy
                ax.plot(x, y, color="#444444", linewidth=0.6, alpha=0.75, zorder=3)
    except Exception as e:
        # Graceful fallback if shapely error
        pass


def plot_map(
    dataset: MSMDataset,
    var_id: str = "t",
    step: int = 0,
    level: Optional[int] = None,
    overlay_wind: bool = True,
    overlay_prmsl: bool = True,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    dpi: int = 150,
) -> plt.Figure:
    """
    Plots a 2D weather map with meteorological fields, contours, and vectors.

    Args:
        dataset: The MSMDataset.
        var_id: Variable identifier ('t', 'prmsl', 'apcp', 'wind', 'tcdc', etc.).
        step: Forecast step in hours (e.g. 0, 3, 6).
        level: Pressure level (hPa) for upper data.
        overlay_wind: If True, draws wind quiver/barbs.
        overlay_prmsl: If True and var_id != 'prmsl', overlays MSLP isobars.
        output_path: Destination path for saving PNG/JPG/PDF.
        figsize: Figure dimensions in inches.
        dpi: Output resolution.

    Returns:
        matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    lons = dataset.lons
    lats = dataset.lats
    LON, LAT = np.meshgrid(lons, lats)

    field = dataset.get_field(var_id, step=step, level=level)
    var_data = None
    unit_str = ""
    title_var = var_id

    if var_id == "wind":
        wind_res = dataset.get_wind(step=step, level=level)
        if wind_res is not None:
            _, _, var_data, _ = wind_res
            unit_str = "m/s"
            title_var = "10m風速" if not dataset.is_upper else f"風速 ({level}hPa)"
            cmap = "YlOrRd"
    elif field is not None:
        var_data = field.display_data
        unit_str = field.display_unit
        title_var = field.name_ja
        param_def = PARAMETER_DEFINITIONS.get(var_id, {})
        cmap = param_def.get("cmap", "viridis")
    else:
        raise ValueError(f"Variable '{var_id}' not found for step={step}, level={level}")

    # Draw variable field
    if var_id == "apcp":
        # Custom precipitation contour
        cmap_rain = LinearSegmentedColormap.from_list("rain", [c[:3] for c in RAIN_COLORS[1:]], N=len(RAIN_LEVELS)-1)
        norm_rain = BoundaryNorm(RAIN_LEVELS, ncolors=cmap_rain.N, clip=True)
        cs = ax.contourf(LON, LAT, var_data, levels=RAIN_LEVELS, cmap=cmap_rain, norm=norm_rain, alpha=0.85, zorder=2)
        cbar = fig.colorbar(cs, ax=ax, orientation="vertical", pad=0.02, shrink=0.85)
        cbar.set_label(f"降水量 ({unit_str})", fontsize=11)
    else:
        cs = ax.contourf(LON, LAT, var_data, levels=40, cmap=cmap, alpha=0.85, zorder=2)
        cbar = fig.colorbar(cs, ax=ax, orientation="vertical", pad=0.02, shrink=0.85)
        cbar.set_label(f"{title_var} ({unit_str})", fontsize=11)

    # Overlay MSLP Isobars (等圧線)
    if overlay_prmsl and var_id not in ["prmsl", "sp"] and not dataset.is_upper:
        p_field = dataset.get_field("prmsl", step=step)
        if p_field is not None:
            p_data = p_field.display_data  # in hPa
            levels = np.arange(960, 1060, 4)  # 4 hPa interval
            cp = ax.contour(LON, LAT, p_data, levels=levels, colors="black", linewidths=0.9, linestyles="-", zorder=4)
            ax.clabel(cp, inline=True, fontsize=8, fmt="%d")

    # Overlay Wind Vectors
    if overlay_wind:
        wind_res = dataset.get_wind(step=step, level=level)
        if wind_res is not None:
            f_u, f_v, _, _ = wind_res
            u_data = f_u.data
            v_data = f_v.data
            # Downsample grid for vector clarity
            step_y = max(1, len(lats) // 25)
            step_x = max(1, len(lons) // 25)
            ax.quiver(
                LON[::step_y, ::step_x],
                LAT[::step_y, ::step_x],
                u_data[::step_y, ::step_x],
                v_data[::step_y, ::step_x],
                color="#111111",
                scale=200,
                width=0.0025,
                alpha=0.75,
                zorder=5,
            )

    # Draw boundaries
    _draw_boundaries(ax)

    # Set map bounds
    ax.set_xlim(lons.min(), lons.max())
    ax.set_ylim(lats.min(), lats.max())
    ax.set_xlabel("経度 (Longitude [°E])", fontsize=10)
    ax.set_ylabel("緯度 (Latitude [°N])", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=1)

    valid_str = field.valid_time.strftime("%Y-%m-%d %H:%M UTC") if field else ""
    ref_str = dataset.ref_time.strftime("%Y-%m-%d %H:%M UTC") if dataset.ref_time else ""
    ax.set_title(
        f"気象庁 GPV-MSM [{title_var}]\n予報時刻: {valid_str} (初期値: {ref_str} +{step}h)",
        fontsize=12,
        weight="bold",
        pad=10,
    )

    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

    return fig


def plot_meteogram(
    dataset: MSMDataset,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    city_name: Optional[str] = "東京",
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (11, 9),
    dpi: int = 150,
) -> plt.Figure:
    """
    Plots a multi-panel meteogram (weather forecast timeseries) for a specific city or coordinate.
    """
    df = extract_point_timeseries(dataset, lat=lat, lon=lon, city_name=city_name)
    if df.empty:
        raise ValueError("No data extracted for meteogram.")

    fig, axes = plt.subplots(4, 1, figsize=figsize, dpi=dpi, sharex=True)

    times = df.index
    target_label = city_name if city_name else f"緯度: {lat:.2f}°, 経度: {lon:.2f}°"

    # Style common to all axes
    for ax in axes:
        ax.tick_params(colors="#333333", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#888888")

    # 1. Temperature
    if "t" in df.columns:
        axes[0].plot(times, df["t"], marker="o", color="#d9534f", linewidth=2.2, label="地上2m気温 (°C)")
        axes[0].set_ylabel("気温 (°C)", fontsize=10, color="#333333", weight="bold")
        axes[0].grid(True, linestyle="--", alpha=0.5, color="#bbbbbb")
        axes[0].legend(loc="upper right", framealpha=0.85)
        for t, val in zip(times, df["t"]):
            axes[0].annotate(
                f"{val:.1f}℃",
                (t, val),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
                color="#b52b27",
                weight="bold",
            )
        t_min, t_max = df["t"].min(), df["t"].max()
        axes[0].set_ylim(t_min - 2, t_max + 3)

    # 2. Pressure
    p_col = "prmsl" if "prmsl" in df.columns else ("sp" if "sp" in df.columns else None)
    if p_col:
        axes[1].plot(times, df[p_col], marker="s", color="#337ab7", linewidth=2, label="海面更生気圧 (hPa)")
        axes[1].set_ylabel("気圧 (hPa)", fontsize=10, color="#333333", weight="bold")
        axes[1].grid(True, linestyle="--", alpha=0.5, color="#bbbbbb")
        axes[1].legend(loc="upper right", framealpha=0.85)
        for t, val in zip(times, df[p_col]):
            axes[1].annotate(
                f"{val:.1f}",
                (t, val),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=8,
                color="#205081",
            )
        p_min, p_max = df[p_col].min(), df[p_col].max()
        axes[1].set_ylim(p_min - 2, p_max + 2)

    # 3. Precipitation & Humidity
    if "apcp" in df.columns:
        axes[2].bar(times, df["apcp"], width=0.025, color="#428bca", alpha=0.85, label="1時間降水量 (mm/h)")
        axes[2].set_ylabel("降水量 (mm/h)", fontsize=10, color="#333333", weight="bold")
        axes[2].set_ylim(bottom=0, top=max(5, df["apcp"].max() * 1.3))
        axes[2].legend(loc="upper left", framealpha=0.85)
    if "r" in df.columns:
        ax_rh = axes[2].twinx()
        ax_rh.plot(times, df["r"], color="#5cb85c", linestyle="--", marker=".", linewidth=1.8, label="相対湿度 (%)")
        ax_rh.set_ylabel("湿度 (%)", fontsize=10, color="#2b542c", weight="bold")
        ax_rh.tick_params(colors="#2b542c", labelsize=9)
        ax_rh.set_ylim(0, 105)
        ax_rh.legend(loc="upper right", framealpha=0.85)
    axes[2].grid(True, linestyle="--", alpha=0.5, color="#bbbbbb")

    # 4. Wind Speed and Direction
    if "wind_speed" in df.columns:
        axes[3].plot(times, df["wind_speed"], marker="^", color="#f0ad4e", linewidth=2.2, label="10m風速 (m/s)")
        axes[3].set_ylabel("風速 (m/s)", fontsize=10, color="#333333", weight="bold")
        axes[3].grid(True, linestyle="--", alpha=0.5, color="#bbbbbb")
        axes[3].set_ylim(bottom=0, top=max(5, df["wind_speed"].max() * 1.3))
        axes[3].legend(loc="upper right", framealpha=0.85)
        # Annotate wind direction
        if "wind_dir_deg" in df.columns:
            for t, spd, deg in zip(times, df["wind_speed"], df["wind_dir_deg"]):
                # Convert meteorological direction to compass 8-way string
                dirs = ["北", "北東", "東", "南東", "南", "南西", "西", "北西"]
                d_idx = int((deg + 22.5) // 45) % 8
                axes[3].annotate(
                    f"{dirs[d_idx]}\n{spd:.1f}m",
                    (t, spd),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=8,
                    color="#8a6d3b",
                )

    # X-axis formatting
    import matplotlib.dates as mdates
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d\n%H:00"))
    axes[3].set_xlabel("予報日時 (UTC)", fontsize=10, color="#333333")
    fig.autofmt_xdate(rotation=0, ha="center")

    fig.suptitle(f"気象庁 GPV-MSM ピンポイント時系列予報（メテオグラム）: 【{target_label}】", fontsize=13, weight="bold", y=0.99)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

    return fig
