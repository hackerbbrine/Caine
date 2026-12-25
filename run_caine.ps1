<#
  run_caine.ps1 — launch Caine: the GPU brain engine + the Unity body, linked
  over the shared-memory bridge.

  Usage (from the repo root):
      ./run_caine.ps1                 # 50k neurons, fresh brain (babbling)
      ./run_caine.ps1 -Neurons 100000 # bigger brain
      ./run_caine.ps1 -Load brain.bin # resume a saved brain
      ./run_caine.ps1 -Save brain.bin # save the brain when it exits
      ./run_caine.ps1 -Teach          # embodied: watch Caine learn to orient
                                       #   toward a target (deep-RL tutor)
      ./run_caine.ps1 -Mind           # Caine's composed mind, live in his body:
                                       #   resumes caine_mind.bin if it exists
                                       #   (else a newborn), autosaves every minute
      ./run_caine.ps1 -Mind -Brain other.bin   # a different saved mind

  Starts engine.exe (which creates the bridge), waits for the bridge to appear,
  then launches the built Unity player. Closing the player stops the engine
  (-Mind: it saves the brain first).
#>
param(
    [int]$Neurons = 50000,
    [string]$Load = "",
    [string]$Save = "",
    [switch]$Teach,
    [switch]$Mind,
    [string]$Brain = "caine_mind.bin",
    [switch]$Rebuild
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$engineExe = Join-Path $root "engine/target/release/engine.exe"
$playerExe = Join-Path $root "unity/Build/Caine.exe"
$unity = "C:/Program Files/Unity/Hub/Editor/6000.0.64f1/Editor/Unity.exe"
$bridge = Join-Path ([System.IO.Path]::GetTempPath()) "caine_bridge.shm"

# 1. Engine — build if missing or -Rebuild
if ($Rebuild -or -not (Test-Path $engineExe)) {
    Write-Host "[run] building engine (cargo build --release)..." -ForegroundColor Cyan
    Push-Location (Join-Path $root "engine")
    cargo build --release
    Pop-Location
}
if (-not (Test-Path $engineExe)) { throw "engine not found at $engineExe" }

# 2. Player — build via Unity if missing or -Rebuild
if ($Rebuild -or -not (Test-Path $playerExe)) {
    if (-not (Test-Path $unity)) {
        throw "Unity player missing and Unity not found at $unity. Build it in the Editor: menu Caine > Build Player."
    }
    Write-Host "[run] building Unity player (headless)..." -ForegroundColor Cyan
    $plog = Join-Path ([System.IO.Path]::GetTempPath()) "caine_unity_build.log"
    & $unity -batchmode -quit -nographics `
        -projectPath (Join-Path $root "unity") `
        -logFile $plog `
        -executeMethod Caine.CaineBuildPlayer.Build
    if (-not (Test-Path $playerExe)) { throw "player build failed; see $plog" }
}

# 3. Fresh bridge
if (Test-Path $bridge) { Remove-Item $bridge -Force }

# 4. Start the engine
if ($Mind) {
    # One brain, always on: resume the saved mind (or start a newborn) and keep
    # saving it, so his life carries over between sessions.
    $brainPath = Join-Path $root $Brain
    $engineArgs = @("--mind", "--save", $brainPath)
    if (Test-Path $brainPath) {
        $engineArgs += @("--load", $brainPath)
        Write-Host "[run] starting engine: Caine's mind (resuming $Brain)..." -ForegroundColor Green
    } else {
        Write-Host "[run] starting engine: Caine's mind (newborn; will be saved to $Brain)..." -ForegroundColor Green
    }
} elseif ($Teach) {
    # Embodied teaching loop: the deep-RL tutor trains Caine to orient toward a
    # target. Its brain is purpose-built (small), so -Neurons/-Load/-Save are
    # not used here.
    $engineArgs = @("--embody")
    if ($Load) { $engineArgs += @("--load", $Load) } # resume a taught brain
    if ($Save) { $engineArgs += @("--save", $Save) } # persist the taught brain
    Write-Host "[run] starting engine: embodied teaching (orient + track a target)..." -ForegroundColor Green
} else {
    $engineArgs = @("--n", $Neurons)
    if ($Load) { $engineArgs += @("--load", $Load) }
    if ($Save) { $engineArgs += @("--save", $Save) }
    Write-Host "[run] starting engine: $Neurons neurons..." -ForegroundColor Green
}
$engine = Start-Process -FilePath $engineExe -ArgumentList $engineArgs -PassThru

# 5. Wait for the bridge (engine builds connectivity first)
Write-Host "[run] waiting for the bridge..." -ForegroundColor Green
$deadline = (Get-Date).AddSeconds(60)
while (-not (Test-Path $bridge)) {
    if ($engine.HasExited) { throw "engine exited before opening the bridge (exit $($engine.ExitCode))." }
    if ((Get-Date) -gt $deadline) { throw "timed out waiting for the bridge." }
    Start-Sleep -Milliseconds 200
}
Write-Host "[run] bridge up. launching Caine's body..." -ForegroundColor Green

# 6. Launch the player (windowed) and wait for the user to close it. The player
#    is a GUI program, and PowerShell's `&` does not wait for those: wait on
#    the process itself, or the engine would be stopped the moment it starts.
$player = Start-Process -FilePath $playerExe -PassThru `
    -ArgumentList @("-screen-width", "1280", "-screen-height", "720", "-screen-fullscreen", "0")
$player.WaitForExit()

# 7. Player closed → stop the engine. Ask it to quit over the bridge first
#    (command 4 = quit at 0x80), so --mind saves the brain on its way out; force
#    it only if it is still running after that (other modes ignore the command).
Write-Host "[run] player closed; stopping engine." -ForegroundColor Cyan
if (-not $engine.HasExited) {
    try {
        $fs = [System.IO.File]::Open($bridge, 'Open', 'ReadWrite', 'ReadWrite')
        try {
            $fs.Position = 0x80
            $fs.Write([BitConverter]::GetBytes([uint32]4), 0, 4)
            $fs.Flush()
        } finally { $fs.Close() }
    } catch { }
    if (-not $engine.WaitForExit(15000)) {
        Stop-Process -Id $engine.Id -Force -ErrorAction SilentlyContinue
    }
}
if (Test-Path $bridge) { Remove-Item $bridge -Force -ErrorAction SilentlyContinue }
Write-Host "[run] done." -ForegroundColor Cyan
