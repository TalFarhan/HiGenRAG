param([int[]]$WaitPids)
Set-Location "C:\Users\TAL SHAUL\Documents\agents_pro"
Add-Type -Namespace W -Name Q -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.Q]::SetThreadExecutionState([uint32]2147483649) | Out-Null
$py = ".\venv\Scripts\python.exe"
$log = "output_experiments\run_queue.log"
function Note($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -Append -Encoding utf8 $log }

Note "queue started; waiting for PIDs $($WaitPids -join ',')"
while (Get-Process -Id $WaitPids -ErrorAction SilentlyContinue) { Start-Sleep 60 }
Note "FiQA doc-budget finished"

Note "TopiOCQA doc-budget start"
& $py -u scripts\experiment_doc_budget.py --dataset topiocqa --db-path output_experiments\topiocqa_doc_budget\qdrant_db --out-dir output_experiments\topiocqa_doc_budget *> output_experiments\topiocqa_doc_budget\run2.log
Note "TopiOCQA doc-budget exit $LASTEXITCODE"

$q = "output_experiments\qasper_full"
New-Item -ItemType Directory -Force $q | Out-Null
foreach ($r in "dense", "bm25", "hybrid") {
    Note "QASPER full ($r) start"
    & $py -u scripts\experiment_qasper.py --n-papers 281 --out-dir $q --retriever $r *> "$q\run_$r.log"
    Note "QASPER full ($r) exit $LASTEXITCODE"
}

[W.Q]::SetThreadExecutionState([uint32]2147483648) | Out-Null
Note "queue done"
