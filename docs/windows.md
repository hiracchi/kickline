# Windows 11 でのセットアップ・起動ガイド

Windows 11 のセキュリティ機能である **スマート アプリ コントロール（SAC: Smart App Control）** が有効な環境では、未署名の配布実行ファイル（`kickline.exe`）や、`uv` が自動取得するスタンドアロン版 Python（`python-build-standalone`）がブロックされます。

本ガイドでは、SAC の有効／無効に応じた導入方法の選び方と、SAC が有効な PC でも動作する **「公式 Python + uv」方式** の手順を説明します。

> [!NOTE]
> `kickline` の配布実行ファイルへのコード署名は、費用および手続きの面から現状行っていません。

---

## 1. どの方法を選ぶか

まず、お使いの Windows 11 PC で **スマート アプリ コントロール** が有効かどうかを確認してください。

**確認方法:**
Windows の **「設定」** → **「プライバシーとセキュリティ」** → **「Windows セキュリティ」** → **「アプリとブラウザーの制御」** → **「スマート アプリ コントロールの設定」**

| PC の状態 | 推奨する方法 | 備考 |
|---|---|---|
| SAC が **オフ**（またはオフにできる） | **配布 exe（`kickline.exe`）** | Python 不要。SmartScreen 警告が出た場合の対処は [docs/build.md](build.md) を参照 |
| SAC が **オン**（またはオフにできない／したくない） | **公式 Python + `uv`（本ガイド）** | SmartScreen と違い「実行」ボタンが出ず `kickline.exe` は起動できないため、署名付きの公式 Python を使用 |

> [!TIP]
> SAC が「評価中」の場合も環境によってはブロック対象となることがあります。`kickline.exe` を起動できない場合は本ガイドの手順をお使いください。

---

## 2. 手順（PowerShell）

Windows の **PowerShell** を開いて、以下の手順を順に実行します。対応している Python バージョンは **3.14〜3.15**（既定は **3.15**）です。

### 2.1 `uv` のインストール

`uv.exe` 本体は SAC が有効な環境でも動作します。以下を実行してインストールします。

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

インストール後、**PowerShell を一度閉じて開き直し**、コマンドが認識されることを確認します。

```powershell
uv --version
```

### 2.2 公式 Python のインストール

PSF（Python Software Foundation）による電子署名が付いた公式 Python をインストールします。`winget` が使える場合は以下のコマンドで導入できます（3.15 を推奨、3.14 でも可）。

```powershell
winget install -e --id Python.Python.3.15
```

（Python 3.14 を使う場合は `Python.Python.3.14` を指定してください。）

`winget` が使えない場合は、[python.org の Windows ダウンロードページ](https://www.python.org/downloads/windows/) から Python 3.15（または 3.14）の **「Windows installer (64-bit)」** をダウンロードして実行してください。

インストール後、PowerShell を開き直して認識されていることを確認します。

```powershell
py --list
```

`-V:3.15` または `-V:3.14` が一覧に表示されれば準備完了です。

### 2.3 コードの入手

以下のいずれかの方法で `kickline` のソースコードを入手します。

- **ZIP でダウンロードする場合**: [GitHub リポジトリ](https://github.com/hiracchi/kickline) の **Code** → **Download ZIP** をクリックしてダウンロードし、任意のフォルダへ展開する。
- **Git を使う場合**:
  ```powershell
  git clone https://github.com/hiracchi/kickline.git
  ```

### 2.4 環境作成（公式 Python を使う設定）

展開（または clone）したフォルダへ移動し、`UV_PYTHON_PREFERENCE=only-system` を指定して `uv` が自動取得の Python ではなくインストール済みの公式 Python を使うようにして環境を作成します。

```powershell
cd <展開先フォルダ>
$env:UV_PYTHON_PREFERENCE = "only-system"
uv sync
```

> [!IMPORTANT]
> リポジトリの `.python-version` は `3.15` を指定しています。公式 Python **3.14 だけ**を入れている場合は、環境変数で 3.14 を使うよう指定してから `uv sync` を実行してください（`.python-version` は書き換えないでください）。
>
> ```powershell
> $env:UV_PYTHON = "3.14"
> uv sync
> ```

#### （任意）`UV_PYTHON_PREFERENCE` を恒久設定する

新しい PowerShell を開くたびに `$env:UV_PYTHON_PREFERENCE = "only-system"` を入力しなくて済むように、ユーザー環境変数として保存することもできます。

```powershell
[Environment]::SetEnvironmentVariable("UV_PYTHON_PREFERENCE", "only-system", "User")
```

設定後は PowerShell を開き直すと反映されます（他のプロジェクトで `uv` 管理の Python を使いたい場合は、環境変数を削除するか値を上書きしてください）。

### 2.5 起動とコマンド例

SAC が有効な環境では、`uv run kickline`（`uv` が仮想環境内に生成する起動用の小さな `.exe` を経由）がブロックされる可能性があるため、**`uv run python -m kickline ...`** の形式で起動します。

#### GUI の起動

```powershell
uv run python -m kickline gui
```

（※ `UV_PYTHON_PREFERENCE` を恒久設定していない新しい PowerShell では、先に `$env:UV_PYTHON_PREFERENCE = "only-system"` を実行してください。）

#### CLI の例

キャリブレーション（GUI なし・自動読み取り）:

```powershell
uv run python -m kickline calibrate --image reference.mp4 --video run01.mp4 --config config.json --no-gui
```

走行動画の解析（HUD 動画あり）:

```powershell
uv run python -m kickline analyze --video run01.mp4 --config config.json --hud
```

---

## 3. トラブルシューティング

| 症状・エラーメッセージ | 原因 | 対処方法 |
|---|---|---|
| `Failed to query Python interpreter ... (os error 4551)`（アプリケーション制御ポリシーによってこのファイルがブロックされました） | `uv` がダウンロードした Python（`python-build-standalone`）の `python.exe` が SAC にブロックされている | `$env:UV_PYTHON_PREFERENCE = "only-system"` を設定したうえで、2.2 の公式 Python（3.14 または 3.15）を使い、`uv sync` を実行する |
| `No interpreter found for Python 3.14 in search path or registry`（または 3.15 など同様のエラー） | 対応範囲（3.14〜3.15）の公式 Python が未インストール、または環境変数が未反映 | `py --list` で 3.14 または 3.15 が入っているか確認し、未導入なら 2.2 の手順でインストールして PowerShell を開き直す |
| `uv run kickline` がブロックされる | 仮想環境内に `uv` が生成する起動用の小さな `.exe` が SAC にブロックされている可能性がある | 代わりに `uv run python -m kickline gui` のように `python -m kickline` 形式で実行する |
| 上記でも `uv` 経由で動かない場合（最終手段） | 何らかの環境要因で `uv` による実行が妨げられている | `uv` を使わず、公式 Python 標準の `venv` と `pip` で環境を作成する（下記コマンド参照） |

**`uv` を使わない方法（最終手段）:**

```powershell
py -3.15 -m venv .venv
.venv\Scripts\python -m pip install .
.venv\Scripts\python -m kickline gui
```

（Python 3.14 を入れた場合は `py -3.14` に読み替えてください。）

---

## 4. 補足: スマート アプリ コントロール（SAC）をオフにする場合の注意

- Windows のバージョンによっては、**SAC を一度オフにすると、Windows を再インストール（初期化）しない限りオンに戻せない**場合があります。配布 exe を動かす目的だけで安易にオフにしないことを推奨します。
- 会社・学校などの **組織管理 PC** では、管理者が設定を固定している場合やセキュリティ規定でオフにできない場合があります。必ず組織の管理者のルールに従ってください。
