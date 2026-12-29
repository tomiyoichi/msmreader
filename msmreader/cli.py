# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""
Command-line interface (CLI) for msmreader.
"""

from __future__ import annotations
import os
import sys
import argparse
import json

# Ensure stdout/stderr handle UTF-8 cleanly on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
from msmreader.reader import MSMDataset
from msmreader.subset import extract_area, extract_point_timeseries
from msmreader.visualizer import plot_map, plot_meteogram
from msmreader.converter import to_netcdf, to_geotiff, to_csv, to_geojson_contours
from msmreader.metadata import AREA_PRESETS, MAJOR_CITIES, PARAMETER_DEFINITIONS


def print_info(dataset: MSMDataset):
    """Pretty prints dataset inspection metadata to terminal."""
    s = dataset.summary()
    print("=" * 65)
    print(f"  気象庁 GPV-MSM データ判読レポート")
    print("=" * 65)
    print(f"■ ファイル名      : {s['filename']}")
    print(f"■ データ種別      : {s['type_label']}")
    print(f"■ 初期予報時刻    : {s['ref_time']}")
    print(f"■ 予報時間 (FT)   : {s['steps']} 時間後 (全{len(s['steps'])}時刻)")
    if s["is_upper"]:
        print(f"■ 気圧面 (Levels) : {s['levels']} hPa")
    print(f"■ 格子点数 (Nj,Ni): {s['grid']['nj']} x {s['grid']['ni']} (計 {s['grid']['nj']*s['grid']['ni']:,} 点)")
    print(f"■ 緯度範囲        : {s['grid']['lat_min']:.3f}°N ～ {s['grid']['lat_max']:.3f}°N (Δlat={s['grid']['dlat']:.4f}°)")
    print(f"■ 経度範囲        : {s['grid']['lon_min']:.3f}°E ～ {s['grid']['lon_max']:.3f}°E (Δlon={s['grid']['dlon']:.4f}°)")
    print(f"■ 総フィールド数  : {s['total_fields']} レコード")
    print("-" * 65)
    print(f"{'ID':<12} {'日本語名称':<20} {'単位':<10} {'階層種別':<18}")
    print("-" * 65)
    for v in s["variables"]:
        print(f"{v['var_id']:<12} {v['name_ja']:<20} {v['unit']:<10} {v['level_type']:<18}")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(
        prog="msmreader",
        description="気象庁 GPV-MSM データの判読、可視化、エリア抽出、フォーマット変換ツール",
    )
    subparsers = parser.add_subparsers(dest="command", help="利用可能なコマンド")

    # 1. info
    p_info = subparsers.add_parser("info", help="GRIB2ファイルのメタデータ判読・一覧表示")
    p_info.add_argument("file", help="MSM GRIB2ファイルパス")
    p_info.add_argument("--json", action="store_true", help="JSON形式で出力")

    # 2. plot
    p_plot = subparsers.add_parser("plot", help="2D平面気象天気図の作成・保存")
    p_plot.add_argument("file", help="MSM GRIB2ファイルパス")
    p_plot.add_argument("--var", default="t", help="気象要素 (t, prmsl, apcp, wind, r, tcdc, gh, 等)")
    p_plot.add_argument("--step", type=int, default=0, help="予報時間 (FT: 0, 1, 2...)")
    p_plot.add_argument("--level", type=int, default=None, help="気圧面 (hPa) [気圧面データ用]")
    p_plot.add_argument("--output", default="msm_plot.png", help="保存先画像パス (.png, .jpg)")
    p_plot.add_argument("--no-wind", action="store_true", help="風速ベクトルの重畳を無効化")
    p_plot.add_argument("--no-prmsl", action="store_true", help="等圧線の重畳を無効化")
    p_plot.add_argument("--area", choices=list(AREA_PRESETS.keys()), help="地域プリセットで切り出し描画")

    # 3. meteogram
    p_meteo = subparsers.add_parser("meteogram", help="特定地点の時系列予報グラフ（メテオグラム）作成")
    p_meteo.add_argument("file", help="MSM GRIB2ファイルパス")
    p_meteo.add_argument("--city", default="東京", help="都市名 (東京, 大阪, 札幌, 名古屋, 福岡 等)")
    p_meteo.add_argument("--lat", type=float, help="緯度")
    p_meteo.add_argument("--lon", type=float, help="経度")
    p_meteo.add_argument("--output", default="meteogram.png", help="保存先画像パス")

    # 4. extract
    p_extract = subparsers.add_parser("extract", help="特定エリアの切り出し (Subsetting)")
    p_extract.add_argument("file", help="MSM GRIB2ファイルパス")
    p_extract.add_argument("--area", choices=list(AREA_PRESETS.keys()), help="地域プリセット")
    p_extract.add_argument("--bbox", help="矩形範囲 (lat_min,lat_max,lon_min,lon_max)")
    p_extract.add_argument("--output", required=True, help="切り出し後NetCDF出力先 (.nc)")

    # 5. convert
    p_conv = subparsers.add_parser("convert", help="各種フォーマットへの変換 (NetCDF, GeoTIFF, CSV, GeoJSON)")
    p_conv.add_argument("file", help="MSM GRIB2ファイルパス")
    p_conv.add_argument("--format", choices=["netcdf", "geotiff", "csv", "geojson"], required=True)
    p_conv.add_argument("--output", required=True, help="変換後出力ファイルパス")
    p_conv.add_argument("--var", default="t", help="対象要素 (GeoTIFF, GeoJSON, CSV用)")
    p_conv.add_argument("--step", type=int, default=0, help="対象予報時間")
    p_conv.add_argument("--level", type=int, default=None, help="対象気圧面 (hPa)")
    p_conv.add_argument("--city", help="地点CSV出力用の都市名")

    # 6. web
    p_web = subparsers.add_parser("web", help="インタラクティブ Web ダッシュボードの起動")
    p_web.add_argument("--port", type=int, default=8000, help="待受ポート番号 (デフォルト: 8000)")
    p_web.add_argument("--host", default="127.0.0.1", help="ホストアドレス")
    p_web.add_argument("--file", help="初期読み込みするGRIB2ファイル")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "info":
        ds = MSMDataset(args.file)
        if args.json:
            print(json.dumps(ds.summary(), ensure_ascii=False, indent=2))
        else:
            print_info(ds)

    elif args.command == "plot":
        ds = MSMDataset(args.file)
        if args.area:
            ds = extract_area(ds, area_name=args.area)
        plot_map(
            dataset=ds,
            var_id=args.var,
            step=args.step,
            level=args.level,
            overlay_wind=not args.no_wind,
            overlay_prmsl=not args.no_prmsl,
            output_path=args.output,
        )
        print(f"Weather map successfully saved to: {os.path.abspath(args.output)}")

    elif args.command == "meteogram":
        ds = MSMDataset(args.file)
        plot_meteogram(
            dataset=ds,
            lat=args.lat,
            lon=args.lon,
            city_name=args.city,
            output_path=args.output,
        )
        print(f"Meteogram successfully saved to: {os.path.abspath(args.output)}")

    elif args.command == "extract":
        ds = MSMDataset(args.file)
        bbox = None
        if args.bbox:
            bbox = tuple(map(float, args.bbox.split(",")))
        subset_ds = extract_area(ds, bbox=bbox, area_name=args.area)
        out = to_netcdf(subset_ds, args.output)
        print(f"Extracted area saved to NetCDF: {out}")

    elif args.command == "convert":
        ds = MSMDataset(args.file)
        fmt = args.format.lower()
        if fmt == "netcdf":
            out = to_netcdf(ds, args.output)
        elif fmt == "geotiff":
            out = to_geotiff(ds, args.output, var_id=args.var, step=args.step, level=args.level)
        elif fmt == "csv":
            if args.city or (hasattr(args, "lat") and args.lat is not None):
                out = to_csv(ds, args.output, mode="point", city_name=args.city or "東京")
            else:
                out = to_csv(ds, args.output, mode="grid", var_id=args.var, step=args.step)
        elif fmt == "geojson":
            out = to_geojson_contours(ds, args.output, var_id=args.var, step=args.step)
        print(f"Converted file successfully saved to: {out}")

    elif args.command == "web":
        from msmreader.web.app import run_server
        run_server(host=args.host, port=args.port, default_file=args.file)


if __name__ == "__main__":
    main()
