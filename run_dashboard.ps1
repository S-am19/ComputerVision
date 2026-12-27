$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$localDependencies = Join-Path $PSScriptRoot '.runtime-deps'
if (Test-Path $localDependencies) {
    $env:PYTHONPATH = "$PSScriptRoot;$localDependencies"
}
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
