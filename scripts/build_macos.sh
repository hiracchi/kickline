#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if ! command -v uv >/dev/null 2>&1; then
    echo "エラー: uv が見つかりません。uv をインストールしてから再実行してください。" >&2
    exit 1
fi

# Homebrew 版 Python には Tkinter がないことがあるため、uv が配布する Python だけを使う
export UV_PYTHON_PREFERENCE=only-managed

ARCH="$(uname -m)"

echo "[1/2] 依存関係を同期しています..."
uv sync --group dev

echo "[2/2] PyInstaller で実行ファイルをビルドしています (${ARCH})..."
uv run pyinstaller --clean --noconfirm packaging/kickline.spec

if [[ ! -f "dist/kickline" ]]; then
    echo "エラー: 成果物 dist/kickline が見つかりません。" >&2
    exit 1
fi

OUT_FILE="dist/kickline-${ARCH}"
cp "dist/kickline" "${OUT_FILE}"
chmod +x "${OUT_FILE}"

echo ""
echo "ビルドが完了しました。"
echo "成果物: dist/kickline"
echo "アーキテクチャ別コピー: ${OUT_FILE}"
