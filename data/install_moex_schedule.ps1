# Ставит три ежедневных забора Мосбиржи.
# 13:00, 18:00 и 02:00 считаются по Москве. Планировщик Windows берёт местные часы.
$ErrorActionPreference = "Stop"
$python = (Get-Command python).Source
$script = Join-Path $PSScriptRoot "moex_refresh.py"
$runner = Join-Path $PSScriptRoot "run_moex_refresh.cmd"
@(
    "@echo off"
    "`"$python`" `"$script`" %*"
) | Set-Content -Path $runner -Encoding ASCII
$times = & $python $script --print-times
$map = @{}
foreach ($line in $times) {
    $parts = $line -split " "
    $map[$parts[0]] = ($parts[-2])
}
$tasks = @(
    @{ Name = "Investor-MOEX-day"; Slot = "day"; Time = $map["day"] },
    @{ Name = "Investor-MOEX-evening"; Slot = "evening"; Time = $map["evening"] },
    @{ Name = "Investor-MOEX-night"; Slot = "night"; Time = $map["night"] }
)
foreach ($task in $tasks) {
    $tr = "$runner --slot $($task.Slot)"
    schtasks /Create /F /TN $task.Name /SC DAILY /ST $task.Time /TR $tr
    if ($LASTEXITCODE -ne 0) {
        throw "Не удалось создать задачу $($task.Name)"
    }
    Write-Output "$($task.Name) $($task.Time) local, slot $($task.Slot)"
}
