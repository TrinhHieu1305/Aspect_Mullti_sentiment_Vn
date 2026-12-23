$projectRoot = $PSScriptRoot
Write-Output 'Content 1 handoff: PROJECT_WORKTREE.md, WORK_SUMMARY.md, PLAN.md'
$summaryPath = Join-Path $projectRoot 'output/content1_validation/verification_summary.json'
if (Test-Path -LiteralPath $summaryPath) {
    $summary = Get-Content -LiteralPath $summaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Output ('CPU regression: {0} tests, {1} errors, {2} skipped' -f $summary.regression.tests, $summary.regression.errors, $summary.regression.skipped)
    Write-Output ('Optimizer smoke: {0}, {1} configurations' -f $summary.optimizer_smoke.status, $summary.optimizer_smoke.configurations)
    Write-Output ('Local P40 preflight: {0}' -f $summary.p40_preflight.status)
    $summary.p40_preflight.errors | ForEach-Object { Write-Output ('  - ' + $_) }
} else {
    Write-Output 'No verification_summary.json; verification is not established.'
}
$repositoryPath = Join-Path $projectRoot '.worktrees/content1-history.git'
if (Test-Path -LiteralPath $repositoryPath) {
    git "--git-dir=$repositoryPath" worktree list
}
Write-Output 'Pretrained/P40 training results have not been produced in this handoff.'
