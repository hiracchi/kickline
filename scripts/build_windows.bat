@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0.."

where uv >nul 2>&1
if errorlevel 1 (
    echo エラー: uv が見つかりません。uv をインストールしてから再実行してください。
    exit /b 1
)

echo [1/2] 依存関係を同期しています...
uv sync --group dev
if errorlevel 1 (
    echo エラー: uv sync --group dev に失敗しました。
    exit /b 1
)

echo [2/2] PyInstaller で実行ファイルをビルドしています...
uv run pyinstaller --clean --noconfirm packaging/kickline.spec
if errorlevel 1 (
    echo エラー: PyInstaller のビルドに失敗しました。
    exit /b 1
)

if not exist "dist\kickline.exe" (
    echo エラー: 成果物 dist\kickline.exe が見つかりません。
    exit /b 1
)

echo.
echo ビルドが完了しました。成果物: dist\kickline.exe
endlocal
