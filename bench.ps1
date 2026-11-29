param(
    [Parameter(Mandatory=$true)]
    [string]$FilePath,
    [int]$BlockMb = 32
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $FilePath)) {
    Write-Error "Файл не найден: $FilePath"
    exit 1
}

$item = Get-Item $FilePath
$rawSize = $item.Length
$rawMb = $rawSize / 1MB

$nscomp = "d:\projects\desktop\nscomp\target\release\nscomp.exe"
$sevenz = "C:\Program Files\7-Zip\7z.exe"
$rar    = "C:\Program Files\WinRAR\Rar.exe"

$tmp = Join-Path $env:TEMP ("nscomp_bench_" + [Guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Force $tmp | Out-Null

function Run-Bench($name, $outArc, $compBlock, $decBlock) {
    $swC = [System.Diagnostics.Stopwatch]::StartNew()
    & $compBlock | Out-Null
    $swC.Stop()
    $arcSize = (Get-Item $outArc).Length

    $decDir = Join-Path $tmp ("dec_" + [Guid]::NewGuid().ToString("N").Substring(0,6))
    New-Item -ItemType Directory -Force $decDir | Out-Null

    $swD = [System.Diagnostics.Stopwatch]::StartNew()
    & $decBlock $decDir | Out-Null
    $swD.Stop()

    Remove-Item -Recurse -Force $decDir, $outArc -ErrorAction SilentlyContinue

    $ratio = ($arcSize / $rawSize) * 100.0
    $cSec = $swC.Elapsed.TotalSeconds
    $dSec = $swD.Elapsed.TotalSeconds
    $cSpd = $rawMb / [Math]::Max($cSec, 0.001)
    $dSpd = $rawMb / [Math]::Max($dSec, 0.001)

    [PSCustomObject]@{
        Archiver = $name
        SizeKB   = [Math]::Round($arcSize / 1KB, 0)
        Ratio    = "{0:N2}%" -f $ratio
        CompSec  = "{0:N2} s" -f $cSec
        CompMBs  = "{0:N1} MB/s" -f $cSpd
        DecSec   = "{0:N2} s" -f $dSec
        DecMBs   = "{0:N1} MB/s" -f $dSpd
    }
}

Write-Host ("Benchmarking: {0} ({1:N2} MB / {2:N0} bytes)" -f $item.Name, $rawMb, $rawSize) -ForegroundColor Cyan
$results = @()

if (Test-Path $nscomp) {
    $arc = Join-Path $tmp "out.nsc"
    $results += Run-Bench "NSComp NS11 (-b $BlockMb)" $arc `
        { & $nscomp c $FilePath $arc -b $BlockMb } `
        { param($d) & $nscomp d $arc (Join-Path $d "out.bin") }

    $arcFast = Join-Path $tmp "out_fast.nsc"
    $results += Run-Bench "NSComp LZP-4 (fast)" $arcFast `
        { & $nscomp cf $FilePath $arcFast -b $BlockMb } `
        { param($d) & $nscomp d $arcFast (Join-Path $d "out.bin") }
}

if (Test-Path $sevenz) {
    $arc7z5 = Join-Path $tmp "out_mx5.7z"
    $results += Run-Bench "7-Zip (.7z -mx=5)" $arc7z5 `
        { & $sevenz a -t7z -mx=5 -y $arc7z5 $FilePath } `
        { param($d) & $sevenz x -y "-o$d" $arc7z5 }

    $arc7z9 = Join-Path $tmp "out_mx9.7z"
    $results += Run-Bench "7-Zip (.7z -mx=9)" $arc7z9 `
        { & $sevenz a -t7z -mx=9 -y $arc7z9 $FilePath } `
        { param($d) & $sevenz x -y "-o$d" $arc7z9 }

    $arcZip = Join-Path $tmp "out.zip"
    $results += Run-Bench "7-Zip (.zip -mx=5)" $arcZip `
        { & $sevenz a -tzip -mx=5 -y $arcZip $FilePath } `
        { param($d) & $sevenz x -y "-o$d" $arcZip }
}

if (Test-Path $rar) {
    $arcRar3 = Join-Path $tmp "out_m3.rar"
    $results += Run-Bench "WinRAR (RAR5 -m3)" $arcRar3 `
        { & $rar a -ma5 -m3 -ep1 -y $arcRar3 $FilePath } `
        { param($d) & $rar x -y $arcRar3 "$d\" }

    $arcRar5 = Join-Path $tmp "out_m5.rar"
    $results += Run-Bench "WinRAR (RAR5 -m5)" $arcRar5 `
        { & $rar a -ma5 -m5 -ep1 -y $arcRar5 $FilePath } `
        { param($d) & $rar x -y $arcRar5 "$d\" }
}

Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
$results | Format-Table -AutoSize
