param(
    [Parameter(Mandatory=$true)]
    [string]$AppDir
)
$ErrorActionPreference = "SilentlyContinue"

try {
    $msixPath = Join-Path $AppDir "NSCompShell.msix"
    $cerPath = Join-Path $AppDir "NSCompShell.cer"

    if (-not (Test-Path $msixPath)) { exit 0 }

    # Only run on Windows 11 (build >= 22000)
    $build = [Environment]::OSVersion.Version.Build
    if ($build -lt 22000) { exit 0 }

    # Ensure certificate is trusted in LocalMachine\TrustedPeople & Root (required for signed sparse MSIX)
    if (Test-Path $cerPath) {
        $certObj = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($cerPath)
        $tp = Get-ChildItem "Cert:\LocalMachine\TrustedPeople" -ErrorAction SilentlyContinue | Where-Object { $_.Thumbprint -eq $certObj.Thumbprint }
        $rt = Get-ChildItem "Cert:\LocalMachine\Root" -ErrorAction SilentlyContinue | Where-Object { $_.Thumbprint -eq $certObj.Thumbprint }
        if (-not $tp -or -not $rt) {
            $escCer = $cerPath.Replace("'", "''")
            $cmd = "Import-Certificate -FilePath '$escCer' -CertStoreLocation 'Cert:\LocalMachine\TrustedPeople' | Out-Null; Import-Certificate -FilePath '$escCer' -CertStoreLocation 'Cert:\LocalMachine\Root' | Out-Null"
            $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
            if ($isAdmin) {
                Invoke-Expression $cmd
            } else {
                $proc = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -WindowStyle Hidden -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $cmd)
                if (-not $proc -or $proc.ExitCode -ne 0) {
                    # User declined UAC — skip Win11 sparse registration gracefully without failing Setup
                    exit 0
                }
            }
        }
    }

    # Remove previous registration if present, then register Sparse MSIX with ExternalLocation
    Get-AppxPackage -Name "NSComp.ShellExt" -ErrorAction SilentlyContinue | Remove-AppxPackage -ErrorAction SilentlyContinue
    Add-AppxPackage -Path $msixPath -ExternalLocation $AppDir -ErrorAction Stop
} catch {
    # Never fail Inno Setup installation if Win11 sparse registration is blocked or cancelled
    exit 0
}
