$ErrorActionPreference = "Continue"
Set-Location "C:\Users\TAL SHAUL\Documents\agents_pro"
$queueLog = "output_experiments\run_queue.log"

while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'experiment_size_controls.py --dataset scifact' }) {
    Start-Sleep 30
}
Add-Content $queueLog "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') size controls: scifact finished, starting fiqa"
.\venv\Scripts\python.exe -u scripts\experiment_size_controls.py --dataset fiqa --budget-dir output_experiments\fiqa_doc_budget --out-dir output_experiments\fiqa_size_controls --skip-parity *> output_experiments\fiqa_size_controls.log
Add-Content $queueLog "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') size controls: fiqa finished (exit $LASTEXITCODE)"
