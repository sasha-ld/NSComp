$ErrorActionPreference = "SilentlyContinue"
Get-AppxPackage -Name "NSComp.ShellExt" | Remove-AppxPackage
