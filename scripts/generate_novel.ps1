param(
  [Parameter(Mandatory=$true)][string]$BookRoot,
  [int]$TargetChapters = 120,
  [int]$TargetWords = 300000,
  [int]$BatchSize = 2,
  [int]$MaxRounds = 200,
  [switch]$WithReview
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $repoRoot

Set-Location $BookRoot

python -m novel config check
python -m novel setting sync
python -m novel validate setting
python -m novel validate outline

$round = 0
while ($round -lt $MaxRounds) {
  $chapterFiles = Get-ChildItem -Path .\chapters -Filter '第*章.md' -ErrorAction SilentlyContinue
  $chapterNums = @()
  foreach ($f in $chapterFiles) {
    if ($f.Name -match '第(\d+)章\.md') { $chapterNums += [int]$Matches[1] }
  }
  $chapterCount = ($chapterNums | Select-Object -Unique).Count

  $wordCount = 0
  foreach ($f in $chapterFiles) {
    $wordCount += (Get-Content -Raw $f.FullName).Length
  }

  if ($chapterCount -ge $TargetChapters -and $wordCount -ge $TargetWords) { break }

  $start = 1
  if ($chapterNums.Count -gt 0) { $start = (($chapterNums | Measure-Object -Maximum).Maximum + 1) }
  $end = $start + $BatchSize - 1

  Write-Host "[autogen] round=$($round+1) write $start-$end"
  python -m novel write "$start-$end"
  if ($WithReview) { python -m novel review "$start-$end" }

  $round++
}

python -m novel rag stats
Write-Host "[autogen] completed"
