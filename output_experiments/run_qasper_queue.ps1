Set-Location "C:\Users\TAL SHAUL\Documents\agents_pro"
Add-Type -Namespace W -Name Q -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.Q]::SetThreadExecutionState([uint32]2147483649) | Out-Null
$py = ".\venv\Scripts\python.exe"
$q = "output_experiments\qasper_full"
$log = "output_experiments\run_queue.log"
function Note($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -Append -Encoding utf8 $log }

foreach ($r in "dense", "bm25", "hybrid") {
    Note "QASPER full ($r) start [detached]"
    & $py -u scripts\experiment_qasper.py --n-papers 281 --out-dir $q --retriever $r *> "$q\run_${r}_full.log"
    Note "QASPER full ($r) exit $LASTEXITCODE"
}

[W.Q]::SetThreadExecutionState([uint32]2147483648) | Out-Null
Note "QASPER queue done"
