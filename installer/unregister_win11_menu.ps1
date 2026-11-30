$ErrorActionPreference = "SilentlyContinue"
Get-AppxPackage -Name "NSComp.ShellExt" | Remove-AppxPackage
Get-ChildItem -Path Cert:\LocalMachine\TrustedPeople | Where-Object { $_.Subject -like "*CN=NSComp Shell Extension*" } | Remove-Item -Force
