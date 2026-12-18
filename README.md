# kickline

キックボードに取り付けたカメラの走行動画から、地面の白線に対する横ズレ（cm、タイヤ幅換算）をフレームごとに計測し、CSV・グラフ・HUD 動画を出力する解析ツールです。Windows 11 および macOS に対応しています。

## 主な機能

- **巻尺の赤ラベルによる自動キャリブレーション**: 地面に置いた巻尺（10 cm ごとの赤ラベル・1 cm 目盛）から縮尺と計測ラインを自動検出（手動クリックでの補正にも対応）
- **車体中心線の自動推定**: 寸法基準画像（既定。影のない屋内撮影を想定）から車体位置を推定し、確認画面での手動修正にも対応
- **影や部分的な隠れに強い白線検出**: HSV 色空間と局所適応しきい値、RANSAC による直線当てはめにより、日なた・影の境界や緑線・車体・ストップウォッチによる隠れに対応
- **時間方向の誤検出除去（後処理フィルタ）**: 前後フレームの連続性・変化量・白線幅をもとにスパイクや孤立した誤検出を除去
- **区間ごとの区分割合集計**: 動画全体または手動指定区間ごとに、タイヤ幅換算の横ズレ区分（`≤-2` 〜 `≥+2`、`T` はタイヤ 1 本分の幅）の割合を集計
- **HUD 動画出力（H.264）**: 定規・区分マーカー・基準線・白線・ズレ矢印・状態パネル・直近 5 秒のミニグラフを重ねた `hud.mp4` を出力
- **GUI と CLI の両対応**: デスクトップ GUI（Tkinter）とコマンドライン（CLI）の両方で同じ解析処理を実行可能

## 符号と単位

- **横ズレの符号**: 車体が白線より**右**にずれたとき **＋**（左にずれたとき **－**）となります。
  - `横ズレ [cm] = (基準 x - 白線中心 x) / 縮尺 [px/cm]`
- **タイヤ幅換算（T）**: **T** はタイヤ 1 本分の幅（`tire_width_cm`、設定ファイルまたは GUI で変更可能）を表します。
  - `横ズレ [T] = 横ズレ [cm] / tire_width_cm`
- **角度 [deg]**: 画像上の白線の傾きから求める概算値です（車体が白線に対して右を向いているとき **＋**）。

## インストール / 入手方法

### 実行ファイルをダウンロードする場合（Python 不要）

GitHub Actions の **「Build Executables」** ワークフローの実行結果ページ下部にある **Artifacts** から、お使いの OS・CPU に合った実行ファイルをダウンロードして展開してください。

- Windows 11 (x64): `kickline-windows-x64`（`kickline.exe`）
- macOS (Apple Silicon): `kickline-macos-arm64`（`kickline-arm64`）
- macOS (Intel): `kickline-macos-x86_64`（`kickline-x86_64`）

> [!NOTE]
> - 配布される実行ファイルは未署名のため、初回起動時に macOS の Gatekeeper や Windows 11 の SmartScreen による警告が表示されることがあります。対処手順は [docs/build.md](docs/build.md) を参照してください。
> - **Windows 11 で「スマート アプリ コントロール（SAC）」が有効な PC** では、SmartScreen のような「実行」ボタンが表示されず `kickline.exe` がブロックされます。その場合は実行ファイルではなく、公式 Python と `uv` を用いる手順（[docs/windows.md](docs/windows.md)）を参照してください。

### ソースから実行する場合

Python 3.14〜3.15 環境（既定は `.python-version` の `3.15`）を管理するため [uv](https://docs.astral.sh/uv/) を使用します（Python は `uv` が自動で取得します）。Windows 11 の SAC 有効環境で使う場合は [docs/windows.md](docs/windows.md) を参照してください。

```bash
git clone https://github.com/hiracchi/kickline.git
cd kickline
uv sync
uv run kickline
```

## 使い方

### GUI

実行ファイルをダブルクリック（Windows は `kickline.exe`、macOS は実行権限付与後に `./kickline-arm64` または `./kickline-x86_64`）するか、以下のコマンドでデスクトップ GUI（「kickline 白線ズレ解析」）が起動します。

```bash
uv run kickline gui
```

1. **動画選択**: 「走行動画」の「参照」から動画（例: `run01.mp4`）を選択すると、同じフォルダ内の寸法基準ファイルや `config.json` が自動で補完されます（`tkinterdnd2` が導入されている環境ではドラッグ＆ドロップにも対応）。
2. **キャリブレーション**: タイヤ幅や区間設定を確認し、「キャリブレーション」ボタンをクリックします。完了後に確認ウィンドウが開くので、「この結果を採用」または「手動で修正」（画像クリックで調整して「再計算」）を行います。
3. **解析開始**: 出力オプション（HUD 動画・確認用動画・誤検出の除去）を選択し、「解析開始」ボタンをクリックします（実行中は「中止」が可能）。
4. **結果確認**: 解析完了後、検出率・除去フレーム数・区間ごとの区分割合が画面内の表に表示されます。「グラフを開く」「HUD動画を開く」「出力フォルダを開く」ボタンから結果を直接開けます。

### CLI

ソースから実行する場合は先頭に `uv run` を付けてください（配布実行ファイルの場合は `kickline.exe` や `./kickline-arm64` に置き換えます）。

#### 1. キャリブレーション（`calibrate`）

対話確認つきでキャリブレーションを実行する例:

```bash
uv run kickline calibrate --image reference.mp4 --video run01.mp4 --config config.json
```

GUI ウィンドウを表示せず、巻尺の自動読み取りのみで実行する例（SSH 接続などのヘッドレス環境向け）:

```bash
uv run kickline calibrate --image reference.mp4 --video run01.mp4 --config config.json --tape auto --no-gui
```

巻尺の 2 点と車体基準 `ref_x` を座標で直接指定する例:

```bash
uv run kickline calibrate --image reference.mp4 --video run01.mp4 --config config.json --tape "200,180,30,1000,180,70" --ref-x 590 --no-gui
```

主なオプション:
- `--image`: 寸法基準画像または動画のパス（必須）
- `--video`: 走行動画のパス（必須）
- `--config`: 設定ファイル（`config.json`）のパス（必須）
- `--tape`: `"auto"` で自動読み取り、または `"x1,y1,cm1,x2,y2,cm2"` で `--image` の画像座標を指定（省略時は自動読み取りを試行）
- `--ref-x`: 車体中心線の基準 x 座標 [px] を手動指定（自動推定より優先）
- `--no-gui`: GUI ウィンドウを表示せずに実行（`--tape` 省略時は自動読み取りを使用）
- `--body-source`: 車体中心線の推定元（`image` または `video`、既定: `image`）
- `--preview-dir`: 確認用画像の保存先ディレクトリ（省略時は `--config` と同じフォルダ）

#### 2. 動画の解析（`analyze`）

HUD 動画と確認用動画を生成して解析を実行する例:

```bash
uv run kickline analyze --video run01.mp4 --config config.json --out result_dir --hud --debug-video
```

後処理フィルタ（時間方向の誤検出除去）を無効にして解析する例:

```bash
uv run kickline analyze --video run01.mp4 --config config.json --no-postfilter
```

主なオプション:
- `--video`: 走行動画のパス（必須）
- `--config`: 設定ファイル（`config.json`）のパス（省略時は既定設定を使用）
- `--out`: 出力先ディレクトリ（省略時は `<動画名>_result/`）
- `--hud`: HUD を重ねた動画 `hud.mp4` を出力
- `--debug-video`: 検出結果やマスク領域を重畳した確認用動画 `debug.mp4` を出力
- `--no-postfilter`: 時間方向の整合性チェックによる誤検出除去を無効化

#### 3. その他のサブコマンド

- `uv run kickline info --video run01.mp4`: 動画の解像度・FPS・フレーム数・再生時間を表示
- `uv run kickline detect-test --video run01.mp4 --config config.json --frames 200,470,700 --out preview_dir`: 指定フレーム（省略時は等間隔 12 フレーム）で白線検出を試し、確認用画像を保存
- `uv run kickline --version`: バージョンを表示

## 出力ファイル

出力先フォルダ（既定は `<動画名>_result/`）に以下のファイルが生成されます。

| ファイル名 | 条件 | 内容 |
|---|---|---|
| `frames.csv` | 常時出力 | フレームごとの時刻、区間名、白線中心 x、横ズレ（cm / T）、角度概算、平滑化値、信頼度、検出フラグ、後処理の除去理由などを記録した CSV（BOM 付き UTF-8） |
| `summary.csv` | 常時出力 | 区間ごとの検出率、後処理除去数、横ズレと角度の統計値、タイヤ幅換算の区分割合 [%] をまとめた集計 CSV（Excel 用に BOM 付き UTF-8） |
| `offset_timeseries.png` | 常時出力 | 横ズレの時系列推移グラフ（区間境界線とタイヤ幅換算の第 2 軸付き） |
| `offset_histogram.png` | 常時出力 | 区間ごとの横ズレ区分割合の棒グラフ |
| `hud.mp4` | `--hud` または GUI「HUD動画」 | 定規、区分マーカー、基準線、白線、ズレ矢印、状態パネル、直近 5 秒のミニグラフを重ねた H.264 動画（音声なし） |
| `debug.mp4` | `--debug-video` または GUI「確認用動画(debug)」 | 検出した白線、計測ライン、基準線、マスク領域、基本数値を重ねた H.264 確認用動画（音声なし） |

## 設定ファイル（`config.json`）

`calibrate` コマンド（または GUI のキャリブレーション）を実行すると、`config.json` の `calibration` 項目が自動で書き込まれます。`tire_width_cm`・`section`・`bins_tire` などの解析パラメータはユーザーが編集します（`tire_width_cm` と `section` は GUI からも変更・保存できます）。

動画全体を 1 区間として解析する最小の例:

```json
{
  "calibration": {
    "image_size": [1280, 720],
    "px_per_cm": 24.6,
    "measure_row_y": 183,
    "ref_x": 590.0,
    "body_centerline": [[590.0, 719.0], [590.0, 183.0]]
  },
  "tire_width_cm": 10.0,
  "section": {
    "mode": "whole",
    "manual": []
  },
  "bins_tire": [-2, -1, 0, 1, 2]
}
```

区間を時刻 [秒] で手動指定する場合（`mode: "manual"`）の例:

```json
  "section": {
    "mode": "manual",
    "manual": [
      { "name": "スタート〜POINT1", "start_s": 3.0, "end_s": 20.5 },
      { "name": "POINT1〜POINT2", "start_s": 20.5, "end_s": 42.0 }
    ]
  }
```

省略した項目（`roi`、`detection`、`postfilter` など）には既定値が自動的に適用されます。

## 撮影・キャリブレーションの注意

- **カメラの固定と設定変更時の再キャリブレーション**: カメラの取り付け位置・角度、解像度、フレームレート、画角モード、手ぶれ補正、レンズ補正などを変更した場合は、必ず再度キャリブレーションを行ってください。
- **寸法基準の撮影**: 現在は地面に巻尺を置いて撮影した動画（または実フレーム画像）を寸法基準として使用します。動画プレーヤーのスクリーンショットは実フレームより縮尺がわずかにずれる場合があるため、動画ファイルまたは動画から直接切り出した画像の使用を推奨します。

## 今後の予定

以下の機能は現在**未実装**であり、今後のアップデートで対応予定です。

- **チェッカーボードによるキャリブレーション**: 地面のチェッカーボード撮影から射影変換（ホモグラフィ）を求め、計測ライン以外の位置でのズレ計測および正確な進行方向角度の算出に対応予定（撮影手順は [docs/checkerboard.md](docs/checkerboard.md) を参照）。
- **緑線による区間の自動判定**: `section.mode = "green"` によるスタート・POINT 境界の自動検出は未実装です（現在は `whole` または `manual` を使用してください）。

## ドキュメント

- [docs/windows.md](docs/windows.md) — Windows 11（スマート アプリ コントロール有効環境を含む）でのセットアップ・起動ガイド
- [docs/spec.md](docs/spec.md) — 全体仕様書（処理アルゴリズム、CSV 列定義、パラメータ詳細）
- [docs/build.md](docs/build.md) — 実行ファイルのビルド・配布・初回起動時の警告対処ガイド
- [docs/checkerboard.md](docs/checkerboard.md) — チェッカーボードによるキャリブレーション撮影ガイド（今後の対応予定機能向け）

## 開発

開発用依存関係（`pytest`、`pyinstaller`）のインストールとテスト実行:

```bash
uv sync --group dev
uv run pytest -q
```

単一実行ファイル（PyInstaller）のビルド（クロスコンパイル不可のため、対象 OS 上で実行してください）:

- Windows 11:
  ```bat
  scripts\build_windows.bat
  ```
- macOS（Apple Silicon / Intel）:
  ```bash
  bash scripts/build_macos.sh
  ```

## ライセンス

本ソフトウェアは **GNU General Public License v3.0 or later（GPL-3.0-or-later）** のもとで公開されています。詳細は [LICENSE](LICENSE) を参照してください。

また、配布される実行ファイルには OpenCV、FFmpeg（`imageio-ffmpeg` 経由）などのサードパーティ製ソフトウェアが同梱されており、それぞれのライセンスに従います。
