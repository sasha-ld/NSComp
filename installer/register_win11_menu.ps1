param(
    [Parameter(Mandatory=$true)]
    [string]$AppDir,
    [switch]$NoElevation
)
$ErrorActionPreference = "Stop"

try {
    $msixPath = Join-Path $AppDir "NSCompShell.msix"
    $cerPath = Join-Path $AppDir "NSCompShell.cer"

    if (-not (Test-Path $msixPath)) {
        Write-Warning "Пакет расширения не найден: $msixPath"
        exit 1
    }

    # Only run on Windows 11 (build >= 22000)
    $build = [Environment]::OSVersion.Version.Build
    if ($build -lt 22000) { exit 0 }

    # Ensure certificate is trusted in LocalMachine\TrustedPeople (documented store for signed sparse MSIX)
    # and clean up any legacy trust previously added to LocalMachine\Root by older installers.
    if (Test-Path $cerPath) {
        $certObj = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($cerPath)
        $thumb = $certObj.Thumbprint
        if ($thumb -and $thumb -match '^[0-9A-Fa-f]{40,64}$') {
            $tp = Get-ChildItem "Cert:\LocalMachine\TrustedPeople" -ErrorAction Stop | Where-Object { $_.Thumbprint -eq $thumb }
            $rt = Get-ChildItem "Cert:\LocalMachine\Root" -ErrorAction Stop | Where-Object { $_.Thumbprint -eq $thumb }
            if (-not $tp -or $rt) {
                $escCer = $cerPath.Replace("'", "''")
                $steps = @("`$ErrorActionPreference = 'Stop'")
                if (-not $tp) {
                    $steps += "Import-Certificate -FilePath '$escCer' -CertStoreLocation 'Cert:\LocalMachine\TrustedPeople' | Out-Null"
                }
                if ($rt) {
                    $steps += "Get-ChildItem 'Cert:\LocalMachine\Root' -ErrorAction Stop | Where-Object { `$_.Thumbprint -eq '$thumb' } | Remove-Item -Force -ErrorAction Stop"
                }
                $cmd = $steps -join "; "
                $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
                if ($isAdmin) {
                    Invoke-Expression $cmd
                } elseif ($NoElevation) {
                    Write-Warning "Для обновления хранилищ сертификатов NSComp в LocalMachine нужны права администратора."
                    exit 740
                } else {
                    $proc = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -WindowStyle Hidden -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $cmd)
                    if (-not $proc -or $proc.ExitCode -ne 0) {
                        Write-Warning "Обновление хранилищ сертификатов NSComp в LocalMachine не выполнено (UAC отклонён или ошибка, код: $($proc.ExitCode))."
                        exit 1
                    }
                }
            }
        }
    }

    # Сохраняем сведения о предыдущей регистрации для безопасного обновления и отката при сбое
    $prevPkg = Get-AppxPackage -Name "NSComp.ShellExt" -ErrorAction Stop | Select-Object -First 1
    $prevInstallLoc = if ($prevPkg -and $prevPkg.InstallLocation) { $prevPkg.InstallLocation } else { $null }
    $prevManifest = if ($prevInstallLoc) { Join-Path $prevInstallLoc "AppxManifest.xml" } else { $null }
    $prevExternal = if ($prevPkg -and $prevPkg.ExternalLocation) { $prevPkg.ExternalLocation } else { $null }

    try {
        # Сначала пробуем обновить пакет поверх, не удаляя рабочую регистрацию заранее
        Add-AppxPackage -Path $msixPath -ExternalLocation $AppDir -ForceApplicationShutdown -ErrorAction Stop
    } catch {
        if (-not $prevPkg) {
            throw
        }
        # Резервируем копию старого InstallLocation ДО Remove-AppxPackage;
        # без подтверждённой резервной копии манифеста старую регистрацию не снимаем!
        if (-not $prevInstallLoc -or -not (Test-Path $prevInstallLoc)) {
            throw "Не удалось найти каталог предыдущей регистрации NSComp.ShellExt для резервного копирования; обновление прервано без удаления текущей регистрации."
        }
        $backupDir = Join-Path $env:TEMP ("NSComp_ShellExt_Bak_" + [guid]::NewGuid().ToString("N"))
        try {
            Copy-Item -Path $prevInstallLoc -Destination $backupDir -Recurse -Force -ErrorAction Stop
        } catch {
            if (Test-Path $backupDir) {
                Remove-Item -Path $backupDir -Recurse -Force -ErrorAction SilentlyContinue
            }
            throw "Не удалось создать резервную копию предыдущей регистрации NSComp.ShellExt ($backupDir); старая регистрация сохранена: $_"
        }
        $backupManifest = Join-Path $backupDir "AppxManifest.xml"
        if (-not (Test-Path $backupManifest)) {
            Remove-Item -Path $backupDir -Recurse -Force -ErrorAction SilentlyContinue
            throw "Резервная копия предыдущей регистрации не содержит AppxManifest.xml; старая регистрация сохранена."
        }

        try {
            $prevPkg | Remove-AppxPackage -ErrorAction Stop
        } catch {
            throw "Не удалось снять предыдущую регистрацию NSComp.ShellExt. Резервная копия сохранена в $backupDir. $_"
        }
        try {
            Add-AppxPackage -Path $msixPath -ExternalLocation $AppDir -ErrorAction Stop
            if (Test-Path $backupDir) {
                Remove-Item -Path $backupDir -Recurse -Force -ErrorAction SilentlyContinue
            }
        } catch {
            $installErr = $_
            $rollbackManifest = $null
            $usedBackup = $false
            if ($prevManifest -and (Test-Path $prevManifest)) {
                $rollbackManifest = $prevManifest
            } elseif (Test-Path $backupManifest) {
                $rollbackManifest = $backupManifest
                $usedBackup = $true
            }
            if ($rollbackManifest) {
                try {
                    if ($prevExternal) {
                        Add-AppxPackage -Register $rollbackManifest -ExternalLocation $prevExternal -DisableDevelopmentMode -ErrorAction Stop
                    } else {
                        Add-AppxPackage -Register $rollbackManifest -DisableDevelopmentMode -ErrorAction Stop
                    }
                    if (-not $usedBackup -and (Test-Path $backupDir)) {
                        Remove-Item -Path $backupDir -Recurse -Force -ErrorAction SilentlyContinue
                    }
                } catch {
                    Write-Warning "Не удалось откатить предыдущую регистрацию NSComp.ShellExt: $_"
                }
            }
            throw $installErr
        }
    }
} catch {
    Write-Warning "Ошибка регистрации контекстного меню Windows 11: $_"
    exit 1
}
