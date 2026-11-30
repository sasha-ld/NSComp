param(
    [string]$CertPassword = "NSCompLocalDev2026!"
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$msixDir = Join-Path $PSScriptRoot "msix"
$assetsDir = Join-Path $msixDir "Assets"
$certDir = Join-Path $PSScriptRoot "cert"
$outMsix = Join-Path $PSScriptRoot "NSCompShell.msix"
$outCer = Join-Path $PSScriptRoot "NSCompShell.cer"
$pfxPath = Join-Path $certDir "NSCompShell.pfx"
$dllPath = Join-Path $root "shell-ext\target\release\nscomp_shell.dll"
$iconSrc = Join-Path $root "gui\src-tauri\icons\icon.png"

New-Item -ItemType Directory -Force -Path $assetsDir, $certDir | Out-Null

# 1. Generate resized PNG logos for MSIX manifest
Add-Type -AssemblyName System.Drawing
function Resize-Png($src, $dst, $size) {
    $img = [System.Drawing.Image]::FromFile($src)
    try {
        $bmp = New-Object System.Drawing.Bitmap($size, $size)
        try {
            $g = [System.Drawing.Graphics]::FromImage($bmp)
            try {
                $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                $g.DrawImage($img, 0, 0, $size, $size)
            } finally { $g.Dispose() }
            $bmp.Save($dst, [System.Drawing.Imaging.ImageFormat]::Png)
        } finally { $bmp.Dispose() }
    } finally { $img.Dispose() }
}
Resize-Png $iconSrc (Join-Path $assetsDir "StoreLogo.png") 50
Resize-Png $iconSrc (Join-Path $assetsDir "Square44x44Logo.png") 44
Resize-Png $iconSrc (Join-Path $assetsDir "Square150x150Logo.png") 150

# 2. Ensure self-signed Code Signing certificate (CN=NSComp)
if (-not (Test-Path $pfxPath)) {
    $cert = New-SelfSignedCertificate `
        -Type Custom `
        -Subject "CN=NSComp" `
        -KeyUsage DigitalSignature `
        -FriendlyName "NSComp Shell Extension" `
        -CertStoreLocation "Cert:\CurrentUser\My" `
        -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3", "2.5.29.19={text}") `
        -NotAfter (Get-Date).AddYears(10)
    $sec = ConvertTo-SecureString -String $CertPassword -Force -AsPlainText
    Export-PfxCertificate -Cert $cert -FilePath $pfxPath -Password $sec | Out-Null
    Export-Certificate -Cert $cert -FilePath $outCer | Out-Null
    Write-Host "Generated new certificate: $pfxPath"
} else {
    $x509 = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($pfxPath, $CertPassword)
    [System.IO.File]::WriteAllBytes($outCer, $x509.Export([System.Security.Cryptography.X509Certificates.X509ContentType]::Cert))
}

# 3. Locate Windows SDK tools
$makeappx = Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\bin\*\x64\makeappx.exe' -ErrorAction SilentlyContinue | Select-Object -Last 1 -ExpandProperty FullName
$signtool = Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe' -ErrorAction SilentlyContinue | Select-Object -Last 1 -ExpandProperty FullName
if (-not $makeappx -or -not $signtool) {
    throw "Windows SDK makeappx.exe / signtool.exe not found"
}

# 4. Pack sparse MSIX (/nv skips binary presence check for external-location sparse package)
& $makeappx pack /d $msixDir /p $outMsix /nv /o
if ($LASTEXITCODE -ne 0) { throw "makeappx failed ($LASTEXITCODE)" }

# 5. Sign MSIX and shell DLL
& $signtool sign /fd SHA256 /f $pfxPath /p $CertPassword $outMsix
if ($LASTEXITCODE -ne 0) { throw "signtool MSIX failed ($LASTEXITCODE)" }

if (Test-Path $dllPath) {
    & $signtool sign /fd SHA256 /f $pfxPath /p $CertPassword $dllPath
    if ($LASTEXITCODE -ne 0) { throw "signtool DLL failed ($LASTEXITCODE)" }
}

Write-Host "Successfully built & signed: $outMsix"
