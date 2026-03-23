param(
  [Parameter(Mandatory=$true)][string]$Idea,
  [Parameter(Mandatory=$true)][string]$ProjectName,
  [int]$ChapterCount = 10,
  [switch]$SkipRag,
  [switch]$Overwrite
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $repoRoot
$projectRoot = Join-Path $repoRoot $ProjectName
$logRoot = Join-Path $projectRoot '.novel\logs'

function Invoke-Step {
  param(
    [int]$Index,
    [int]$Total,
    [string]$Name,
    [scriptblock]$Action
  )

  Write-Host "Step $Index/$Total: $Name"
  try {
    & $Action
    Write-Host "OK  - $Name"
    return $true
  }
  catch {
    Write-Host "FAIL - $Name"
    Write-Host "Reason: $($_.Exception.Message)"
    if (Test-Path $logRoot) {
      Write-Host "Logs: $logRoot"
    }
    return $false
  }
}

if ((Test-Path $projectRoot) -and (-not $Overwrite)) {
  throw "Project already exists: $projectRoot. Use -Overwrite to reuse it."
}

$steps = 8
Set-Location $repoRoot

if (-not (Invoke-Step -Index 1 -Total $steps -Name 'init project' -Action {
  if (-not (Test-Path $projectRoot)) {
    python -m novel init $ProjectName
    if ($LASTEXITCODE -ne 0) { throw "novel init failed with exit code $LASTEXITCODE" }
  }
  else {
    Write-Host "WARN - reusing existing project directory"
  }
})) { exit 1 }

Set-Location $projectRoot

if (-not (Invoke-Step -Index 2 -Total $steps -Name 'config check' -Action {
  python -m novel config check
  if ($LASTEXITCODE -ne 0) { throw "config check failed with exit code $LASTEXITCODE" }
})) { exit 1 }

if (-not (Invoke-Step -Index 3 -Total $steps -Name 'plan idea' -Action {
  $args = @('plan', 'idea', '--idea', $Idea, '--overwrite')
  python -m novel @args
  if ($LASTEXITCODE -ne 0) { throw "plan idea failed with exit code $LASTEXITCODE" }
})) { exit 1 }

if (-not (Invoke-Step -Index 4 -Total $steps -Name 'plan stories' -Action {
  python -m novel plan stories 1 --overwrite
  if ($LASTEXITCODE -ne 0) { throw "plan stories failed with exit code $LASTEXITCODE" }
})) { exit 1 }

if (-not (Invoke-Step -Index 5 -Total $steps -Name 'plan chapters' -Action {
  python -m novel plan chapters 1 --overwrite
  if ($LASTEXITCODE -ne 0) { throw "plan chapters failed with exit code $LASTEXITCODE" }
})) { exit 1 }

if (-not (Invoke-Step -Index 6 -Total $steps -Name 'plan backfill' -Action {
  python -m novel plan backfill 1 --overwrite
  if ($LASTEXITCODE -ne 0) { throw "plan backfill failed with exit code $LASTEXITCODE" }
})) { exit 1 }

if (-not (Invoke-Step -Index 7 -Total $steps -Name 'rag rebuild' -Action {
  if ($SkipRag) {
    Write-Host 'WARN - skipping rag rebuild by request'
    return
  }
  python -m novel rag rebuild all
  if ($LASTEXITCODE -ne 0) { throw "rag rebuild failed with exit code $LASTEXITCODE" }
})) { exit 1 }

if (-not (Invoke-Step -Index 8 -Total $steps -Name 'write chapters' -Action {
  for ($i = 1; $i -le $ChapterCount; $i++) {
    Write-Host "Writing chapter $i/$ChapterCount"
    python -m novel write $i
    if ($LASTEXITCODE -ne 0) { throw "write $i failed with exit code $LASTEXITCODE" }
  }
})) { exit 1 }

Write-Host ''
Write-Host 'Generation completed'
Write-Host "- project: $projectRoot"
Write-Host "- chapters: $ChapterCount"
Write-Host "- outline: $(Join-Path $projectRoot 'outline')"
Write-Host "- logs: $logRoot"
