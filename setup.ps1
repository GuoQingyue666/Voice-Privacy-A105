$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$proxyArgs = @()
$settings = Get-ItemProperty 'HKCU:/Software/Microsoft/Windows/CurrentVersion/Internet Settings' -ErrorAction SilentlyContinue
if ($settings.ProxyEnable -eq 1 -and $settings.ProxyServer -match '^127\.0\.0\.1:\d+$') {
    $proxyArgs = @('--proxy', "http://$($settings.ProxyServer)")
}
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python环境创建失败' }
}
& .venv/Scripts/python.exe -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126 @proxyArgs --timeout 60 --retries 2
if ($LASTEXITCODE -ne 0) { throw 'CUDA版PyTorch安装失败，请先检查下载连接。' }
& .venv/Scripts/python.exe -m pip install -r requirements.txt @proxyArgs --timeout 30 --retries 1
if ($LASTEXITCODE -ne 0) { throw '依赖安装失败，请保留错误信息，不要继续训练。' }
& .venv/Scripts/python.exe check_environment.py
& .venv/Scripts/python.exe -m unittest discover -s tests -p test_core.py -v
if ($LASTEXITCODE -ne 0) { throw '核心测试失败，请先排查。' }
Write-Host '依赖与核心测试通过。请检查CUDA状态，再准备真实数据。'
