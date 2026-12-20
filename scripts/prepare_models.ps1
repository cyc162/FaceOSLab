param([string]$Source = "$PSScriptRoot\..\incoming_models")
$ErrorActionPreference = 'Stop'
$Target = Join-Path $PSScriptRoot '..\app\src\main\assets\models'
$Expected = @{
 'det_500m.onnx'='5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a'
 'w600k_mbf.onnx'='9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f'
 'minifasnet_v2.onnx'='6ddec04c380a218f2e64ab2a84ced0edba8786f5991af009862c177791eba3ef'
}
New-Item -ItemType Directory -Force -Path $Target | Out-Null
foreach($Name in $Expected.Keys){
 $To=Join-Path $Target $Name; $From=Join-Path $Source $Name
 if(-not(Test-Path $To -PathType Leaf)){
  if(-not(Test-Path $From -PathType Leaf)){throw "Missing: $Name"}
  if((Get-FileHash $From -Algorithm SHA256).Hash -ne $Expected[$Name]){throw "Hash mismatch: $Name"}
  Copy-Item $From $To
 }
 if((Get-FileHash $To -Algorithm SHA256).Hash -ne $Expected[$Name]){throw "Hash mismatch: $Name"}
 Write-Host "OK $Name"
}
Write-Host 'All 3 bundled model files match the recorded SHA256.'
