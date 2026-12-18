# 実行ファイルのビルド・配布ガイド

`kickline` を PyInstaller で単一実行ファイル（onefile）としてビルドし、Windows 11 および macOS（Apple Silicon / Intel）向けに配布する手順をまとめています。

> **重要:** PyInstaller はクロスコンパイルに対応していません。Windows 向けは Windows 環境で、macOS 向けは各アーキテクチャの macOS 環境（または GitHub Actions）でビルドしてください。

---

## 1. 各 OS でのビルド手順

いずれの OS でも事前に [uv](https://docs.astral.sh/uv/) がインストールされている必要があります（Python 3.14 は `uv` が自動で取得します）。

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

### Windows 11 の例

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

### macOS の例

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

---

## 4. GitHub Actions でのビルド方法

`.github/workflows/build.yml` により、以下の 3 環境の実行ファイルを自動ビルドできます。

- `windows-latest` → `kickline-windows-x64`（`kickline.exe`）
- `macos-latest` → `kickline-macos-arm64`（`kickline-arm64`）
- `macos-13` → `kickline-macos-x86_64`（`kickline-x86_64`）

各環境で `uv run pytest -q` のテストが通ったあとにビルドが実行され、成果物が Artifacts としてアップロードされます。

### トリガー方法

1. **手動実行（`workflow_dispatch`）**
   - GitHub リポジトリの **Actions** タブ → 左メニューから **Build Executables** を選択 → **Run workflow** をクリックして実行します。
2. **タグ push（`v*`）**
   - `v0.1.0` のように `v` で始まるタグを push すると自動で起動します。
   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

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
