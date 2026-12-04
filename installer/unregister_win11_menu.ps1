param(
    [string]$AppDir = $PSScriptRoot,
    [switch]$NoElevation
)

# 1. Удаляем пакет расширения Проводника у текущего пользователя (не требует прав администратора)
try {
    Get-AppxPackage -Name "NSComp.ShellExt" -ErrorAction Stop |
        Remove-AppxPackage -ErrorAction Stop
} catch {
    Write-Warning "Не удалось удалить пакет NSComp.ShellExt у текущего пользователя: $_"
    exit 1
}

$cerPath = Join-Path $AppDir "NSCompShell.cer"
if (-not (Test-Path $cerPath)) {
    exit 0
}

try {
    $certObj = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($cerPath)
    $thumb = $certObj.Thumbprint
} catch {
    Write-Warning "Не удалось прочитать сертификат ${cerPath}: $_"
    exit 1
}

if (-not $thumb -or $thumb -notmatch '^[0-9A-Fa-f]{40,64}$') {
    exit 0
}

# 2. Очищаем хранилища текущего пользователя (без повышения прав)
foreach ($userStore in @("Cert:\CurrentUser\TrustedPeople", "Cert:\CurrentUser\Root")) {
    Get-ChildItem -Path $userStore -ErrorAction SilentlyContinue |
        Where-Object { $_.Thumbprint -eq $thumb } |
        Remove-Item -Force -ErrorAction SilentlyContinue
}

# 3. Проверяем наличие нашего сертификата в LocalMachine (чтение доступно без прав администратора)
$lmStores = @("Cert:\LocalMachine\TrustedPeople", "Cert:\LocalMachine\Root")
$inLocalMachine = $false
foreach ($lmStore in $lmStores) {
    if (Get-ChildItem -Path $lmStore -ErrorAction SilentlyContinue | Where-Object { $_.Thumbprint -eq $thumb }) {
        $inLocalMachine = $true
        break
    }
}

if (-not $inLocalMachine) {
    exit 0
}

# 4. Удаляем сертификат из LocalMachine с повышением прав (симметрично register_win11_menu.ps1),
#    строго проверив без подавления ошибок, что пакет NSComp.ShellExt не используется другими пользователями.
#    Если сам запрос Get-AppxPackage -AllUsers завершился ошибкой, удаление сертификата прерывается!
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)

if ($isAdmin) {
    try {
        $stillUsed = Get-AppxPackage -AllUsers -Name "NSComp.ShellExt" -ErrorAction Stop
    } catch {
        Write-Warning "Не удалось проверить наличие пакета NSComp.ShellExt у других пользователей; удаление сертификата прервано: $_"
        exit 1
    }
    if (-not $stillUsed) {
        $failed = $false
        foreach ($lmStore in $lmStores) {
            try {
                Get-ChildItem -Path $lmStore -ErrorAction Stop |
                    Where-Object { $_.Thumbprint -eq $thumb } |
                    Remove-Item -Force -ErrorAction Stop
            } catch {
                Write-Warning "Не удалось удалить сертификат из ${lmStore}: $_"
                $failed = $true
            }
        }
        if ($failed) { exit 1 }
    }
} elseif ($NoElevation) {
    Write-Warning "Пакет NSComp.ShellExt удалён у текущего пользователя. Сертификат в LocalMachine требует прав администратора для удаления."
    exit 0
} else {
    $elevatedCmd = @"
`$ErrorActionPreference = 'Stop'
`$stillUsed = Get-AppxPackage -AllUsers -Name 'NSComp.ShellExt' -ErrorAction Stop
if (-not `$stillUsed) {
    foreach (`$s in @('Cert:\LocalMachine\TrustedPeople', 'Cert:\LocalMachine\Root')) {
        Get-ChildItem -Path `$s -ErrorAction Stop |
            Where-Object { `$_.Thumbprint -eq '$thumb' } |
            Remove-Item -Force -ErrorAction Stop
    }
}
"@
    try {
        $proc = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -WindowStyle Hidden -ArgumentList @(
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            $elevatedCmd
        )
        if (-not $proc -or $proc.ExitCode -ne 0) {
            Write-Warning "Очистка сертификата NSComp из LocalMachine не выполнена (код выхода: $($proc.ExitCode))."
            exit 1
        }
    } catch {
        Write-Warning "Повышение прав для удаления сертификата NSComp отклонено или завершилось ошибкой: $_"
        exit 1
    }
}
