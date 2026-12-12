# Runs notebooks/06j_table_finetune_v7.ipynb end to end; output notebook is saved after every cell.
. M:\fridge-to-fork\scripts\env.ps1
$env:HF_HUB_OFFLINE = '1'
Set-Location M:\fridge-to-fork\notebooks
$log = 'M:\fridge-to-fork\runs\06j_run.log'
"start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
& M:\fridge-to-fork\.venv\Scripts\python.exe -m papermill 06j_table_finetune_v7.ipynb 06j_table_finetune_v7.ipynb --log-output --request-save-on-cell-execute --kernel python3 *>> $log
"exit $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8

