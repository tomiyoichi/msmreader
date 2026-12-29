# MSMreader: 気象庁 GPV-MSM データ解析・可視化・変換ツールキット

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

気象庁が配信するメソ数値予報モデル **GPV-MSM (Grid Point Value - Meso-Scale Model)** の GRIB2 形式データを自動判読し、2次元気象天気図の描画、ピンポイント時系列予報（メテオグラム）の作成、地域・矩形範囲のエリア切り出し、および GIS/解析標準フォーマット（NetCDF4, GeoTIFF, CSV, GeoJSON）への変換を支援する統合ツールキットです。

---

## 🌟 主な特徴

1. **地上・気圧面データの自動判読**
   - **地上データ (`MSM_Surf` / 5kmメッシュ)**: 気温、海面更生気圧、地上気圧、風速(U/V)、降水量、湿度、各層雲量、全天日射量を自動認識。
   - **気圧面データ (`MSM_Upper` / 10kmメッシュ)**: 100hPa〜1000hPaの各気圧面におけるジオポテンシャル高度、風速(U/V)、気温、鉛直流、湿度を自動認識。
   - 気象庁特有のマルチフィールド GRIB2 構造をネイティブ処理。
2. **高品位なビジュアライゼーション**
   - 日本の海岸線および都道府県境界（内蔵GeoJSON）を重畳した2D平面気象図。
   - 気温・降水量のカラーマップ塗りつぶし、海面更生気圧の等圧線（isobars）、風向風速ベクトル（矢羽・矢印）の複合描画。
   - 主要都市（東京、大阪、札幌など）や任意座標のピンポイント時系列予報（メテオグラム）グラフ作成。
3. **高速エリア切り出し (Subsetting)**
   - 地域プリセット（`kanto`, `kinki`, `chubu`, `tohoku`, `hokkaido`, `kyushu` など）または任意の緯度経度矩形（BBox）で瞬時に格子データをクロップ。
   - 全国サイズ（数十MB）から特定地域（数百KB）へ軽量化。
4. **多彩なフォーマット変換**
   - **NetCDF4 (`.nc`)**: xarray・気象解析・科学技術計算標準。
   - **GeoTIFF (`.tif`)**: QGIS、ArcGIS、GDALなどのGISソフトウェア用ラスター形式（EPSG:4326 WGS84座標系・メタデータタグ付与）。
   - **CSV (`.csv`)**: 地点時系列予報テーブルやグリッド点全データ出力（Excel・Pandas・機械学習用）。
   - **GeoJSON (`.geojson`)**: Web地図（Leaflet, Mapbox, Deck.gl）用の等値線ベクターデータ。
5. **3つの利用インターフェース**
   - **コマンドラインツール (`msm` / `python -m msmreader`)**
   - **ブラウザで動く Web ダッシュボード (`msm web`)**
   - **Python API (`from msmreader import MSMDataset, ...`)**

---

## 🚀 クイックスタート

### 1. コマンドライン (CLI) の使い方

```bash
# GRIB2 ファイルのメタデータ・収録変数の判読
python -m msmreader info sample_msm_surf.bin

# 2D 天気図の作成 (気温 + 等圧線 + 風ベクトル)
python -m msmreader plot sample_msm_surf.bin --var t --step 3 --output weather_map.png

# 関東地方の降水量マップ切り出し描画
python -m msmreader plot sample_msm_surf.bin --var apcp --step 6 --area kanto --output kanto_rain.png

# 東京のピンポイント時系列予報 (メテオグラム) 作成
python -m msmreader meteogram sample_msm_surf.bin --city 東京 --output tokyo_meteo.png

# 近畿地方のデータを切り出して NetCDF に保存
python -m msmreader extract sample_msm_surf.bin --area kinki --output kinki_subset.nc

# 各種フォーマットへの変換
python -m msmreader convert sample_msm_surf.bin --format netcdf --output msm.nc
python -m msmreader convert sample_msm_surf.bin --format geotiff --var t --step 0 --output temp.tif
python -m msmreader convert sample_msm_surf.bin --format csv --city 東京 --output tokyo.csv
python -m msmreader convert sample_msm_surf.bin --format geojson --var t --step 0 --output contours.geojson
```

---

### 2. Web ダッシュボードの起動

ブラウザ上でインタラクティブに操作できる Web UI を提供しています。

```bash
python -m msmreader web --port 8000
```

起動後、ブラウザで `http://127.0.0.1:8000` にアクセスしてください。
- GRIB2 ファイルのドラッグ＆ドロップ読込
- 予報時刻スライダーによる連続変化プレビュー
- 要素切り替え（気温、気圧、雨量、風速など）
- 地域切り出しプレビュー
- メテオグラムの即時表示
- NetCDF / GeoTIFF / CSV のワンクリックダウンロード

---

### 3. Python API での利用例

```python
from msmreader import MSMDataset, extract_area, extract_point_timeseries, plot_map

# 1. データセットの読み込み
ds = MSMDataset("sample_msm_surf.bin")

# メタデータの確認
print("初期予報時刻:", ds.ref_time)
print("予報時間 (FT):", ds.steps)
print("収録変数:", ds.variables)

# 2. 特定フィールドの取得 (地上2m気温, FT=3h)
field = ds.get_field("t", step=3)
temp_celsius = field.display_data  # 摂氏に自動換算
print("平均気温 (℃):", temp_celsius.mean())

# 3. 風向・風速の取得
u_field, v_field, wind_speed, wind_direction = ds.get_wind(step=3)

# 4. エリア切り出し (関東地方)
kanto_ds = extract_area(ds, area_name="kanto")

# 5. ピンポイント地点の時系列予報 (東京)
df_tokyo = extract_point_timeseries(ds, city_name="東京")
print(df_tokyo[["t", "prmsl", "wind_speed", "apcp"]])

# 6. xarray.Dataset に変換して高度な解析
xr_ds = ds.to_xarray()
print(xr_ds)
```

---

## 📊 対応気象要素一覧

| 変数ID | 日本語名称 | 生データ単位 | 表示/換算単位 | 対象レイヤー |
|---|---|---|---|---|
| `prmsl` | 海面更生気圧 | Pa | hPa | 海面 (meanSea) |
| `sp` | 地上気圧 | Pa | hPa | 地表面 (surface) |
| `t` | 気温 | K | °C | 地上2m / 各気圧面 |
| `10u` / `u` | 東西風速 (U成分) | m/s | m/s | 地上10m / 各気圧面 |
| `10v` / `v` | 南北風速 (V成分) | m/s | m/s | 地上10m / 各気圧面 |
| `wind` | 合成風速 | m/s | m/s | 地上10m |
| `r` | 相対湿度 | % | % | 地上2m / 各気圧面 |
| `apcp` | 1時間降水量 | kg/m² | mm/h | 地表面 (surface) |
| `tcdc` | 全雲量 | % | % | 地表面 (surface) |
| `lcc` | 下層雲量 | % | % | 地表面 (surface) |
| `mcc` | 中層雲量 | % | % | 地表面 (surface) |
| `hcc` | 上層雲量 | % | % | 地表面 (surface) |
| `avg_sdswrf`| 全天日射量 | W/m² | W/m² | 地表面 (surface) |
| `gh` | ジオポテンシャル高度 | gpm | m | 各気圧面 (isobaricInhPa) |
| `w` | 鉛直流 | Pa/s | Pa/s | 各気圧面 (isobaricInhPa) |

---

## 🗺️ 地域プリセット一覧

- `japan`: 全国 (全域)
- `hokkaido`: 北海道
- `tohoku`: 東北
- `kanto`: 関東
- `chubu`: 中部・東海・北陸
- `kinki`: 近畿・関西
- `chugoku`: 中国
- `shikoku`: 四国
- `kyushu`: 九州
- `okinawa`: 沖縄・南西諸島

---

## 📦 プロジェクト構造

```
MSMreader/
├── msmreader/
│   ├── __init__.py          # パッケージルート
│   ├── reader.py            # GRIB2マルチフィールドパーサー & MSMDataset
│   ├── metadata.py          # パラメータ定義 & 地域・都市プリセット
│   ├── subset.py            # エリア抽出 (BBox) & ピンポイント地点時系列抽出
│   ├── visualizer.py        # 2D天気図 & メテオグラム描画エンジン
│   ├── converter.py         # NetCDF4 / GeoTIFF / CSV / GeoJSON 変換エンジン
│   ├── cli.py               # コマンドラインツール
│   ├── web/                 # Web ダッシュボード (FastAPI & HTML5)
│   └── data/
│       └── japan_pref.geojson # 都道府県・海岸線ポリゴン (軽量化済)
├── examples/                # サンプル出力画像・データ
├── tests/                   # ユニットテストスイート
├── sample_msm_surf.bin      # 地上サンプル実データ
├── sample_msm_upper.bin     # 気圧面サンプル実データ
├── LICENSE                  # MIT ライセンス
└── pyproject.toml           # パッケージ定義
```

---

## 📄 ライセンス

本ソフトウェアは [MIT License](LICENSE) のもとで公開されています。

Copyright (c) 2026 TOMI Yoichi
