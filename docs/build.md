# 実行ファイルのビルド・配布ガイド

`kickline` を PyInstaller で単一実行ファイル（onefile）としてビルドし、Windows 11 および macOS（Apple Silicon / Intel）向けに配布する手順をまとめています。

> **重要:** PyInstaller はクロスコンパイルに対応していません。Windows 向けは Windows 環境で、macOS 向けは各アーキテクチャの macOS 環境（または GitHub Actions）でビルドしてください。

---

## 1. 各 OS でのビルド手順

いずれの OS でも事前に [uv](https://docs.astral.sh/uv/) がインストールされている必要があります（Python 3.15 を `uv` が自動で取得します。3.14 も利用可能です）。

### Windows 11（`kickline.exe`）

コマンドプロンプトまたは PowerShell でリポジトリ直下に移動し、ビルドスクリプトを実行します。

```bat
scripts\build_windows.bat
```

成功すると `dist\kickline.exe` が生成されます。

### macOS（Apple Silicon: `arm64` / Intel: `x86_64`）

ターミナルでリポジトリ直下に移動し、ビルドスクリプトを実行します。

```bash
bash scripts/build_macos.sh
```

成功すると `dist/kickline` に加え、ビルドした Mac のアーキテクチャ名（`uname -m`）を付与した以下のいずれかが生成されます。

- Apple Silicon Mac の場合: `dist/kickline-arm64`
- Intel Mac の場合: `dist/kickline-x86_64`

### （参考）手動コマンドでビルドする場合

Linux を含む各 OS で直接 PyInstaller を実行する場合は以下のとおりです。

```bash
uv sync --group dev
uv run pyinstaller --clean --noconfirm packaging/kickline.spec
```

---

## 2. 成果物の使い方

生成された実行ファイルは Python や依存ライブラリをインストールしていない環境でも単体で動作します。

### GUI の起動と基本的な使い方

引数なしで実行ファイルを開くだけでデスクトップ GUI（「kickline 白線ズレ解析」）が起動します。

- **Windows 11**: `kickline.exe` をダブルクリック（コンソール画面は自動で隠れます）、またはコマンドプロンプト等で `kickline.exe gui` を実行します。
- **macOS**: ターミナルから `./kickline-arm64`（Intel Mac は `./kickline-x86_64`）を引数なしで実行するか、`./kickline-arm64 gui` を実行します。

GUI 画面では以下の手順で操作できます。

1. **ファイル選択**: 「走行動画」の「参照」ボタンから動画を選ぶと、同じフォルダ内の寸法基準画像と `config.json` が空欄時に自動入力されます（`tkinterdnd2` 同梱時はドラッグ＆ドロップにも対応）。
2. **解析条件の設定**: タイヤ幅 [cm]、区間（「動画全体」または「時刻で指定」で `名前,開始秒,終了秒` を 1 行 1 区間入力）、出力オプション（HUD 動画・確認用動画・誤検出の除去）を設定します。
3. **キャリブレーション**: 「キャリブレーション」を押すと自動読み取りを実行し、巻尺・車体中心線の確認ウィンドウが表示されます。問題なければ「この結果を採用」、調整が必要な場合は「手動で修正」から画像クリックで修正し「再計算」を実行します。
4. **解析と結果確認**: 「解析開始」で進捗バーを見ながら解析を実行できます（途中で「中止」可能）。完了後は区間ごとの検出率・区分割合が表に表示され、「グラフを開く」「HUD動画を開く」「出力フォルダを開く」から結果を直接確認できます。

### Windows 11 の例（CLI）

バージョン確認:

```bat
kickline.exe --version
```

動画情報の確認:

```bat
kickline.exe info --video 走行動画.mp4
```

キャリブレーション（GUI なし・自動読み取り）:

```bat
kickline.exe calibrate --image 寸法基準.png --video 走行動画.mp4 --config config.json --no-gui
```

キャリブレーション（GUI で確認しながら実行する場合）:

```bat
kickline.exe calibrate --image 寸法基準.png --video 走行動画.mp4 --config config.json
```

走行動画の解析:

```bat
kickline.exe analyze --video 走行動画.mp4 --config config.json --out result_dir
```

### macOS の例（CLI）

Apple Silicon の場合は `./kickline-arm64`、Intel Mac の場合は `./kickline-x86_64` を指定します（必要に応じて `chmod +x ./kickline-arm64` で実行権限を付与してください）。

```bash
./kickline-arm64 --version
./kickline-arm64 calibrate --image 寸法基準.png --video 走行動画.mp4 --config config.json --no-gui
./kickline-arm64 analyze --video 走行動画.mp4 --config config.json --out result_dir
```

---

## 3. 未署名バイナリの初回実行時の対処

配布される実行ファイルには開発者証明書によるコード署名が施されていないため、初回起動時に OS のセキュリティ警告が表示されることがあります。

### macOS（Gatekeeper）の警告への対処

インターネットやメール等で受け取ったファイルは隔離属性（quarantine）が付与され、「開発元を検証できないため開けません」等の警告が出ます。以下のいずれかの方法で許可してください。

**方法 A: ターミナルで隔離属性を削除する（推奨）**

```bash
xattr -d com.apple.quarantine ./kickline-arm64
chmod +x ./kickline-arm64
```

Intel Mac の場合は `./kickline-arm64` を `./kickline-x86_64` に読み替えてください。

**方法 B: システム設定から許可する**

1. 一度 `./kickline-arm64` を実行し、ブロックの警告ダイアログを閉じる。
2. **「システム設定」 > 「プライバシーとセキュリティ」** を開く。
3. 下部の「セキュリティ」欄に表示されている `kickline-arm64`（または `kickline-x86_64`）の横にある **「このまま許可」** をクリックする。
4. 再度実行し、確認ダイアログで **「開く」** を選択する。

### Windows 11（SmartScreen）の警告への対処

初回実行時に「Windows によって PC が保護されました」と表示される場合があります。

1. 警告画面内の **「詳細情報」** をクリックする。
2. 下部に表示される **「実行」** ボタンをクリックする。

PowerShell やコマンドプロンプトから実行する場合、ダウンロードしたファイルのプロパティで「ブロックの解除」にチェックを入れて適用するか、PowerShell で以下を実行しておくとスムーズです。

```powershell
Unblock-File .\kickline.exe
```

> [!NOTE]
> Windows 11 の **「スマート アプリ コントロール（SAC）」** が有効な PC では、SmartScreen のような「実行」ボタンが表示されず、未署名の `kickline.exe` は起動できません。SAC が有効な環境では、公式 Python と `uv` を用いる手順（[docs/windows.md](windows.md)）を利用してください。

---

## 4. GitHub Actions でのビルド方法

`.github/workflows/build.yml` により、以下の 3 環境の実行ファイルを自動ビルドできます。

- `windows-latest` → `kickline-windows-x64`（`kickline.exe`）
- `macos-latest` → `kickline-macos-arm64`（`kickline-arm64`）
- `macos-15-intel` → `kickline-macos-x86_64`（`kickline-x86_64`）

各環境で `uv run pytest -q` のテストが通ったあとにビルドが実行され、成果物が Artifacts としてアップロードされます。

### トリガー方法

1. **手動実行（`workflow_dispatch`）**
   - GitHub リポジトリの **Actions** タブ → 左メニューから **Build Executables** を選択 → **Run workflow** をクリックして実行します。
2. **タグ push（`2026.12.0` 形式）**
   - バージョンは「年.月.連番」の暦ベースです。`pyproject.toml` と `src/kickline/__init__.py` の version を更新・コミットしてから、同じ名前のタグを push すると自動で起動します。
   ```bash
   git tag 2026.12.0
   git push origin 2026.12.0
   ```
   - 全 OS のビルドが成功すると GitHub Release が作成され、各 OS 向けの実行ファイル（Windows は zip、macOS は tar.gz）が添付されます。タグと version が一致しない場合、リリースは作られません。

### 成果物のダウンロード

ワークフロー完了後、該当の実行結果ページの最下部にある **Artifacts** セクションから各 OS 向けの zip ファイルをダウンロードして展開してください。

---

## 5. 既知の注意点

- **初回起動・実行開始に数秒かかる**:
  onefile 形式の実行ファイルは、起動のたびに内部の Python ランタイムとライブラリを一時ディレクトリへ展開します。そのため、コマンドを実行してから最初の出力が出るまで数秒程度かかることがあります（正常な動作です）。
- **ウイルス対策ソフトによる誤検知の可能性**:
  PyInstaller の onefile 形式は未署名ブートローダ＋自己展開構造のため、Windows Defender やサードパーティ製ウイルス対策ソフトに誤検知されることがあります。誤検知された場合は、該当ファイルまたは配置フォルダをスキャン除外リストに追加してください。
- **macOS のアーキテクチャ一致**:
  Apple Silicon Mac では `kickline-arm64`、Intel Mac では `kickline-x86_64` を使用してください。
- **OpenCV GUI ウィンドウについて**:
  `calibrate` を `--no-gui` なしで実行する場合は、画面表示が可能なデスクトップ環境（SSH 経由のヘッドレス環境ではないこと）で実行してください。
