# Rebuilds data/processed/recipes.pkl, staples.json (07) and substitutes.json (10). Executed copies go to runs/, originals stay untouched.
param([string[]]$Notebooks = @('07_recipes_prep', '10_substitutions'))
. M:\fridge-to-fork\scripts\env.ps1
# xet downloader hung after finishing bge-m3 on this machine; plain HTTP is reliable
$env:HF_HUB_DISABLE_XET = '1'
# bge-m3 is already in M:\hf-cache; online checks to the Hub hung the kernel
$env:HF_HUB_OFFLINE = '1'
Set-Location M:\fridge-to-fork\notebooks
$log = 'M:\fridge-to-fork\runs\recipes_run.log'
"start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
foreach ($nb in $Notebooks) {
    & M:\fridge-to-fork\.venv\Scripts\python.exe -m papermill "$nb.ipynb" "..\runs\$nb.executed.ipynb" --kernel python3 *>> $log
    "$nb exit $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { break }
}
